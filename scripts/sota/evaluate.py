"""Score cached RF100-VL predictions with the repository's official-protocol evaluation.

Reads ``<pred>/<dataset>/<split>.jsonl`` (format of ``scripts/sota/propose.py``), computes
COCO mAP at maxDets 500 per dataset with ``ovannot.eval.detection.coco_map``, then the mean
over datasets, per domain, and over the datasets outside the dev subset (D3).

Usage: uv run python scripts/sota/evaluate.py --pred DIR --split test [--group all|dev]
       [--name NAME] [--out research/rf100vl_sota/results]
Writes ``<out>/<name>_<split>.json`` (per-dataset numbers and means) and prints a summary.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import yaml

from ovannot.core.coco_io import load_coco
from ovannot.eval.detection import coco_map, restrict_coco
from ovannot.paths import data_root

ROOT = Path(__file__).resolve().parents[2]


def group(name: str) -> list[str]:
    cfg = yaml.safe_load((ROOT / "configs/datasets" / f"rf100vl_{name}.yaml").read_text())
    return cfg["datasets"]


def domains() -> dict[str, str]:
    return json.loads((ROOT / "datasets/rf100vl/domains.json").read_text())["domains"]


def read_predictions(path: Path) -> dict[str, dict]:
    out = {}
    for line in path.read_text().splitlines():
        if line.strip():
            rec = json.loads(line)
            out[rec["image_id"]] = rec
    return out


def score_dataset(
    dataset: str,
    split: str,
    preds: dict[str, dict],
    parity: str = "all",
    only_predicted: bool = False,
    images: list[str] | None = None,
) -> dict:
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
        for (x0, y0, x1, y1), s, lab in zip(rec["boxes"], rec["scores"], rec["labels"]):
            results.append(
                {
                    "image_id": im["id"],
                    "category_id": cats[lab],
                    "bbox": [x0, y0, x1 - x0, y1 - y0],
                    "score": s,
                }
            )
    ap = coco_map(coco, results)
    missing = sum(f"{split}/{im['id']}" not in preds for im in coco["images"])
    return {
        "mAP": ap["mAP"],
        "AP50": ap["AP50"],
        "n_images": len(coco["images"]),
        "missing_images": missing,
    }


def summarise(per_dataset: dict[str, dict]) -> dict:
    dom = domains()
    dev = set(group("dev"))
    by_dom = defaultdict(list)
    for d, m in per_dataset.items():
        by_dom[dom[d]].append(m["mAP"])

    def mean(xs: list[float]) -> float:
        return 100 * sum(xs) / len(xs) if xs else float("nan")

    return {
        "n_datasets": len(per_dataset),
        "mAP": mean([m["mAP"] for m in per_dataset.values()]),
        "AP50": mean([m["AP50"] for m in per_dataset.values()]),
        "mAP_heldout": mean([m["mAP"] for d, m in per_dataset.items() if d not in dev]),
        "per_domain": {k: mean(v) for k, v in sorted(by_dom.items())},
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--pred", required=True, type=Path)
    p.add_argument("--split", default="test")
    p.add_argument("--group", default="all")
    p.add_argument("--name", default=None)
    p.add_argument("--parity", default="all", choices=["all", "odd", "even"])
    p.add_argument("--out", type=Path, default=ROOT / "research/rf100vl_sota/results")
    p.add_argument(
        "--only-predicted", action="store_true", help="score only the images in the predictions"
    )
    p.add_argument(
        "--images",
        type=Path,
        default=None,
        help="JSON {dataset: [image_id, ...]}: score exactly these images (missing = no box), "
        "e.g. research/rf100vl_sota/lists/mt5_test.json; the subset stem is added to the name",
    )
    args = p.parse_args()
    subset = json.loads(args.images.read_text()) if args.images else None
    per_dataset = {}
    for dataset in group(args.group):
        f = args.pred / dataset / f"{args.split}.jsonl"
        if subset is not None and dataset not in subset:  # subset lists may skip datasets
            continue
        if f.exists():
            per_dataset[dataset] = score_dataset(
                dataset,
                args.split,
                read_predictions(f),
                args.parity,
                args.only_predicted,
                subset[dataset] if subset else None,
            )
        elif subset and dataset in subset:  # no prediction file: the dataset scores 0
            per_dataset[dataset] = score_dataset(
                dataset, args.split, {}, args.parity, False, subset[dataset]
            )
    summary = summarise(per_dataset)
    name = args.name or args.pred.name
    if args.images:
        name = f"{name}_{args.images.stem.removesuffix('_' + args.split)}"
    args.out.mkdir(parents=True, exist_ok=True)
    (
        args.out
        / f"{name}_{args.group}_{args.split}{'' if args.parity == 'all' else '_' + args.parity}.json"
    ).write_text(json.dumps({"summary": summary, "per_dataset": per_dataset}, indent=1))
    print(
        f"{name} [{args.group}/{args.split}/{args.parity}] {summary['n_datasets']} datasets: "
        f"mAP {summary['mAP']:.2f}  AP50 {summary['AP50']:.2f}  held-out {summary['mAP_heldout']:.2f}"
    )
    print("  " + "  ".join(f"{k} {v:.1f}" for k, v in summary["per_domain"].items()))


if __name__ == "__main__":
    main()
