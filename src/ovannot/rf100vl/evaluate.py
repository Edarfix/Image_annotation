"""Score cached RF100-VL predictions with the repository's official-protocol evaluation.

Reads ``<pred>/<dataset>/<split>.jsonl`` (cache format of ``common.py``), computes
COCO mAP at maxDets 500 per dataset with ``ovannot.eval.detection.coco_map``, then the mean
over datasets, per domain, and over the datasets outside the dev subset (D3).

Usage: python -m ovannot.rf100vl.evaluate --pred fused/five --split test [--group all|dev]
       [--name NAME] [--images configs/rf100vl/lists/mt5_test.json] [--out results/metrics]
Writes ``<out>/<name>_<split>.json`` (per-dataset numbers and means) and prints a summary.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from ovannot.core.coco_io import load_coco
from ovannot.eval.detection import coco_map, restrict_coco
from ovannot.paths import data_root
from ovannot.rf100vl.common import (
    METRICS,
    cache_dir,
    dataset_list,
    domains,
    group,
    read_predictions,
)


def score_dataset(
    dataset: str,
    split: str,
    preds: dict[str, dict],
    parity: str = "all",
    only_predicted: bool = False,
    images: list[str] | None = None,
) -> dict:
    coco, results = coco_results(dataset, split, preds, parity, only_predicted, images)
    ap = coco_map(coco, results)
    missing = sum(f"{split}/{im['id']}" not in preds for im in coco["images"])
    return {
        "mAP": ap["mAP"],
        "AP50": ap["AP50"],
        "n_images": len(coco["images"]),
        "missing_images": missing,
    }


def coco_results(
    dataset: str,
    split: str,
    preds: dict[str, dict],
    parity: str = "all",
    only_predicted: bool = False,
    images: list[str] | None = None,
) -> tuple[dict, list[dict]]:
    """The ground truth scored (restricted to the images that count) and the predictions as a
    COCO results list (xywh boxes)."""
    coco = load_coco(data_root() / "rf100vl" / dataset / split / "_annotations.coco.json")
    if (
        parity != "all"
    ):  # odd/even coco image ids (few-shot fine-tuning selection / held-out halves)
        keep = 1 if parity == "odd" else 0
        ids = [im["id"] for im in coco["images"] if im["id"] % 2 == keep]
        coco = restrict_coco(coco, ids)
    if images is not None:  # fixed image subset (e.g. the mini-test lists/mt5_test.json)
        keep_ids = set(images)
        coco = restrict_coco(
            coco, [im["id"] for im in coco["images"] if f"{split}/{im['id']}" in keep_ids]
        )
    if only_predicted:  # subset runs (e.g. MLLM-alone on the first N images): score those only
        coco = restrict_coco(
            coco, [im["id"] for im in coco["images"] if f"{split}/{im['id']}" in preds]
        )
    cats = [c["id"] for c in sorted(coco["categories"], key=lambda c: c["id"])]
    results = []
    for im in coco["images"]:
        rec = preds.get(f"{split}/{im['id']}")
        if rec is None:
            continue
        for (x0, y0, x1, y1), s, lab in zip(
            rec["boxes"], rec["scores"], rec["labels"], strict=False
        ):
            results.append(
                {
                    "image_id": im["id"],
                    "category_id": cats[lab],
                    "bbox": [x0, y0, x1 - x0, y1 - y0],
                    "score": s,
                }
            )
    return coco, results


def summarise(per_dataset: dict[str, dict]) -> dict:
    dom = domains()
    dev = set(group("dev"))
    by_dom = defaultdict(list)
    for d, m in per_dataset.items():
        by_dom[dom.get(d, "Custom")].append(m["mAP"])  # a dataset outside RF100-VL: "Custom"

    def mean(xs: list[float]) -> float:
        return 100 * sum(xs) / len(xs) if xs else float("nan")

    return {
        "n_datasets": len(per_dataset),
        "mAP": mean([m["mAP"] for m in per_dataset.values()]),
        "AP50": mean([m["AP50"] for m in per_dataset.values()]),
        "mAP_heldout": mean([m["mAP"] for d, m in per_dataset.items() if d not in dev]),
        "per_domain": {k: mean(v) for k, v in sorted(by_dom.items())},
    }


def _score_task(task: tuple) -> tuple[str, dict | None]:
    pred, split, dataset, subset, parity, only_predicted = task
    f = pred / dataset / f"{split}.jsonl"
    if subset is not None and dataset not in subset:  # subset lists may skip datasets
        return dataset, None
    if f.exists():
        images = subset[dataset] if subset else None
        return dataset, score_dataset(
            dataset, split, read_predictions(f), parity, only_predicted, images
        )
    if subset and dataset in subset:  # no prediction file: the dataset scores 0
        return dataset, score_dataset(dataset, split, {}, parity, False, subset[dataset])
    return dataset, None


def evaluate_dir(
    pred: Path,
    split: str,
    datasets: list[str],
    subset: dict[str, list[str]] | None = None,
    parity: str = "all",
    only_predicted: bool = False,
    jobs: int = 1,
) -> dict[str, dict]:
    """Per-dataset numbers of one cache directory (``summarise`` gives the means), ``jobs``
    datasets at a time.

    With ``subset`` ({dataset: [image_id]}, e.g. a mini-test list) only those images count, and a
    dataset of the subset without a prediction file scores 0."""
    tasks = [(pred, split, d, subset, parity, only_predicted) for d in datasets]
    if jobs > 1:
        with ProcessPoolExecutor(jobs) as pool:
            scored = list(pool.map(_score_task, tasks))
    else:
        scored = [_score_task(t) for t in tasks]
    return {d: m for d, m in scored if m is not None}  # dataset order kept (pool.map is ordered)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--pred", required=True, type=cache_dir)
    p.add_argument("--split", default="test")
    p.add_argument("--group", default="all", help="all, dev, or a,b,c (dataset names)")
    p.add_argument("--name", default=None)
    p.add_argument("--parity", default="all", choices=["all", "odd", "even"])
    p.add_argument("--out", type=Path, default=METRICS)
    p.add_argument(
        "--only-predicted", action="store_true", help="score only the images in the predictions"
    )
    p.add_argument(
        "--images",
        type=Path,
        default=None,
        help="JSON {dataset: [image_id, ...]}: score exactly these images (missing = no box), "
        "e.g. configs/rf100vl/lists/mt5_test.json; the subset stem is added to the name",
    )
    args = p.parse_args()
    subset = json.loads(args.images.read_text()) if args.images else None
    per_dataset = evaluate_dir(
        args.pred, args.split, dataset_list(args.group), subset, args.parity, args.only_predicted
    )
    summary = summarise(per_dataset)
    name = args.name or args.pred.name
    if args.images:
        name = f"{name}_{args.images.stem.removesuffix('_' + args.split)}"
    args.out.mkdir(parents=True, exist_ok=True)
    (
        args.out
        / f"{name}_{args.group}_{args.split}{'' if args.parity == 'all' else '_' + args.parity}"
        ".json"
    ).write_text(json.dumps({"summary": summary, "per_dataset": per_dataset}, indent=1))
    print(
        f"{name} [{args.group}/{args.split}/{args.parity}] {summary['n_datasets']} datasets: "
        f"mAP {summary['mAP']:.2f}  AP50 {summary['AP50']:.2f}  "
        f"held-out {summary['mAP_heldout']:.2f}"
    )
    print("  " + "  ".join(f"{k} {v:.1f}" for k, v in summary["per_domain"].items()))


if __name__ == "__main__":
    main()
