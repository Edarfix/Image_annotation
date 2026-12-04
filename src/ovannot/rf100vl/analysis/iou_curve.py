"""AP and recall of RF100-VL pipelines as a function of the IoU threshold (CPU, cached predictions).

The official number, mAP@[.50:.95], is the mean of AP over 10 IoU thresholds. This module scores
the same cached predictions at every threshold t = 0.05, 0.10, ..., 0.95 with the matching of the
frozen evaluation (pycocotools ``COCOeval``, bbox, area "all", maxDets 500; as
``ovannot.eval.detection.coco_map``, only ``params.iouThrs`` differs), so that one can read how
good a pipeline is depending on how much overlap makes a detection valid:

- ``AP[t]``: average precision over the classes of a dataset when a box counts as correct at
  IoU >= t, then the mean over the datasets (in %);
- ``recall[t]``: share of the ground-truth boxes matched by a same-class box at IoU >= t among
  the 500 kept per image (COCO's greedy matching in score order), mean over classes, then
  datasets (in %).

Check: for every dataset, the mean of AP over t = 0.50..0.95 must equal the stored mAP and AP at
0.50 the stored AP50 of the pipeline's results JSON (``--check``, on by default).

Usage: python -m ovannot.rf100vl.analysis.iou_curve [--jobs 16] [--only NAME ...]
Writes ``results/analysis/iou_curve.json`` (merged with what is already there).
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import time
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from ovannot.eval.detection import MAX_DETS
from ovannot.rf100vl.common import CACHE, LISTS, METRICS, ROOT, group, read_predictions
from ovannot.rf100vl.evaluate import coco_results

OUT = ROOT / "results" / "analysis" / "iou_curve.json"
THRS = np.round(np.arange(0.05, 0.951, 0.05), 2)  # 19 thresholds
OFFICIAL = (THRS >= 0.5 - 1e-9) & (THRS <= 0.95 + 1e-9)  # the 10 thresholds of mAP@[.50:.95]

# name -> (label, cache dir under cache/rf100vl, evaluation set, stored results JSON)
# Evaluation set: "test" = full test (100 datasets), "mt5" = the 500-image mini-test.
PIPELINES = {
    "sam3": ("SAM 3", "proposals/sam3", "test", "zs_sam3_all_test"),
    "mmgdino_l": ("MM-GDINO-L", "proposals/mmgdino_l", "test", "zs_mmgdino_l_all_test"),
    "mllm_q122": ("Qwen3.5-122B alone", "proposals/mllm_q122", "test", "zs_mllm_q122_all_test"),
    "mllm_q122_tight": (
        "Qwen3.5-122B alone, SAM 3-tightened",
        "A/test_mllm_q122",
        "test",
        "A/A_tight_mllm_q122_all_test",
    ),
    "mllm_ml4": (
        "Mistral L4 v2 alone",
        "proposals/mllm_B2_ml4_v2low",
        "test",
        "zs_mllm_ml4v2_all_test",
    ),
    "five": ("five", "fused/five", "test", "zs_five_all_test"),
    "top": (
        "top: five + verifier + 3 MLLMs",
        "A/top_q122_4way",
        "test",
        "zs_top_q122_4way_all_test",
    ),
    "top_tight": (
        "zero-shot best (top_tight)",
        "A/five_q122_4way_tight",
        "test",
        "zs_five_q122_4way_tight_all_test",
    ),
    # chosen pipelines of the 2026-12-04 ablations (configs/pipelines/p10_fusion/variants.yaml)
    "zs_det3": (
        "zs_det3: 3 detectors, verbatim names",
        "fused/zs_det3",
        "test",
        "zs_det3_all_test",
    ),
    "zs_best": ("zero_shot best (zs_best)", "fused/zs_best", "test", "zs_best_all_test"),
    "zsl_eff": ("zsl_eff (efficient, LLM names)", "fused/zsl_eff", "test", "zsl_eff_all_test"),
    "fs_top": ("10-shot top (40.97)", "fused/fs_bl_five", "test", "fs_bl_five_all_test"),
    # mini-test mt5 (500 images): subscription MLLMs
    "five_mt5": ("five", "fused/five", "mt5", "B/B_ref_five_mt5_all_test"),
    "sonnet_mt5": (
        "Claude Sonnet 5.5 alone (prompt v2)",
        "proposals/mllm_B2_sonnet_v2",
        "mt5",
        "B/B2_sonnet_v2_mt5_all_test",
    ),
    "gpt_mt5": ("GPT-5.6 alone", "proposals/mllm_B_gpt", "mt5", "B/B_gpt_mt5_all_test"),
    "five_sonnet_ml4_mt5": (
        "five + Sonnet v2 + ML4 v2 (5:5:1)",
        "fused/B2mt_five_son2v_ml4",
        "mt5",
        "B/B2_five_sonnetv2_ml4_mt5_all_test",
    ),
}


def ap_recall_by_iou(coco: dict, results: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    """AP and recall (fractions) at each threshold of ``THRS`` for one dataset."""
    if not results or not coco["annotations"]:
        return np.zeros(len(THRS)), np.zeros(len(THRS))
    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO()
        gt.dataset = deepcopy(dict(coco))
        gt.createIndex()
        dt = gt.loadRes(deepcopy(results))
        ev = COCOeval(gt, dt, "bbox")
        ev.params.maxDets = list(MAX_DETS)
        ev.params.iouThrs = THRS.astype(float)
        ev.evaluate()
        ev.accumulate()
    prec = ev.eval["precision"][:, :, :, 0, -1]  # [T, R, K]
    rec = ev.eval["recall"][:, :, 0, -1]  # [T, K]
    ap = np.array([p[p > -1].mean() if (p > -1).any() else 0.0 for p in prec])
    rc = np.array([r[r > -1].mean() if (r > -1).any() else 0.0 for r in rec])
    return ap, rc


def _task(task: tuple) -> tuple[str, list[float], list[float]]:
    dataset, cache, images = task
    f = CACHE / cache / dataset / "test.jsonl"
    preds = read_predictions(f) if f.exists() else {}
    coco, results = coco_results(dataset, "test", preds, images=images)
    ap, rc = ap_recall_by_iou(coco, results)
    return dataset, ap.tolist(), rc.tolist()


def run(name: str, jobs: int, check: bool = True) -> dict:
    label, cache, evalset, stored = PIPELINES[name]
    subset = json.loads((LISTS / "mt5_test.json").read_text()) if evalset == "mt5" else None
    datasets = group("all")
    tasks = []
    for d in datasets:
        if subset is not None:
            tasks.append((d, cache, subset[d]))
        elif (CACHE / cache / d / "test.jsonl").exists():
            tasks.append((d, cache, None))
    t0 = time.time()
    with ProcessPoolExecutor(jobs) as pool:
        out = list(pool.map(_task, tasks))
    per_ds = {d: {"AP": ap, "recall": rc} for d, ap, rc in out}
    ref = json.loads((METRICS / f"{stored}.json").read_text())["per_dataset"]
    if check:
        if set(per_ds) != set(ref):
            raise SystemExit(f"{name}: datasets differ from {stored}")
        worst = 0.0
        for d, v in per_ds.items():
            ap = np.array(v["AP"])
            worst = max(
                worst,
                abs(ap[OFFICIAL].mean() - ref[d]["mAP"]),
                abs(ap[np.isclose(THRS, 0.5)][0] - ref[d]["AP50"]),
            )
        if worst > 1e-6:
            raise SystemExit(f"{name}: differs from {stored} by up to {worst:.2e}")
    ap = 100 * np.mean([v["AP"] for v in per_ds.values()], axis=0)
    rc = 100 * np.mean([v["recall"] for v in per_ds.values()], axis=0)
    print(
        f"{name:22s} {len(per_ds)} datasets, {time.time() - t0:.0f}s: "
        f"mAP {ap[OFFICIAL].mean():.2f}  AP@.1 {ap[1]:.1f}  AP@.5 {ap[9]:.1f}  "
        f"AP@.75 {ap[14]:.1f}  AP@.9 {ap[17]:.1f}" + ("  (checked)" if check else "")
    )
    return {
        "label": label,
        "cache": cache,
        "evalset": evalset,
        "results_json": stored,
        "checked_against_results_json": check,
        "n_datasets": len(per_ds),
        "AP": ap.tolist(),
        "recall": rc.tolist(),
        "per_dataset": per_ds,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--jobs", type=int, default=16)
    p.add_argument("--only", nargs="*", default=None, help="pipeline names (default: all)")
    p.add_argument("--no-check", action="store_true")
    args = p.parse_args()
    data = json.loads(OUT.read_text()) if OUT.exists() else {}
    data["thresholds"] = THRS.tolist()
    data.setdefault("pipelines", {})
    for name in args.only or list(PIPELINES):
        data["pipelines"][name] = run(name, args.jobs, not args.no_check)
        OUT.write_text(json.dumps(data, indent=1))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
