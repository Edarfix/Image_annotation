"""Apply SAM 3 box tightening (``tighten.py`` cache) to cached predictions (CPU).

For each refined box (old box b, SAM mask box t, SAM predicted IoU q):
- gate: refine only if IoU(b, t) >= ``--gate-iou`` and q >= ``--gate-sam`` (else keep b);
- new box = (1 - lam) * b + lam * t   (lam = 1: replace, 0.5: average);
- score *= q ** beta (beta = 0: unchanged) for refined boxes.
Boxes beyond the cached top-K are kept as they are.

Usage:
  python -m ovannot.rf100vl.tighten_apply --pred DIR --tight tight/TAG --out DIR --split valid --group dev
         [--lam 1] [--gate-iou 0.5] [--gate-sam 0] [--beta 0]
  python -m ovannot.rf100vl.tighten_apply --pred DIR --tight DIR --split valid --group dev --sweep NAME
         [--only-predicted]   (grid over lam x gate-iou x gate-sam x beta, scored in memory,
                               written to results/metrics/A/sweep_NAME.json)
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np

from ovannot.rf100vl.common import (
    METRICS,
    cache_dir,
    dataset_list,
    read_predictions,
    write_predictions,
)
from ovannot.rf100vl.evaluate import score_dataset, summarise


def iou_pairs(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    x0 = np.maximum(a[:, 0], b[:, 0])
    y0 = np.maximum(a[:, 1], b[:, 1])
    x1 = np.minimum(a[:, 2], b[:, 2])
    y1 = np.minimum(a[:, 3], b[:, 3])
    inter = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    bb = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(aa + bb - inter, 1e-9)


def apply(rec: dict, t: dict | None, lam: float, g_iou: float, g_sam: float, beta: float) -> dict:
    if t is None or not t["idx"]:
        return rec
    boxes = [list(b) for b in rec["boxes"]]
    scores = list(rec["scores"])
    idx = [i for i, tb in zip(t["idx"], t["tbox"], strict=True) if tb is not None]
    if not idx:
        return rec
    keep = [k for k, tb in enumerate(t["tbox"]) if tb is not None]
    old = np.array([rec["boxes"][i] for i in idx], dtype=float)
    new = np.array([t["tbox"][k] for k in keep], dtype=float)
    q = np.array([t["iou"][k] for k in keep], dtype=float)
    ok = (iou_pairs(old, new) >= g_iou) & (q >= g_sam)
    mix = (1 - lam) * old + lam * new
    for j, i in enumerate(idx):
        if ok[j]:
            boxes[i] = [round(float(v), 2) for v in mix[j]]
            if beta:
                scores[i] = float(scores[i]) * float(max(q[j], 1e-3)) ** beta
    return {**rec, "boxes": boxes, "scores": scores}


def load(pred: Path, tight: Path, datasets: list[str], split: str):
    data = {}
    for d in datasets:
        f = pred / d / f"{split}.jsonl"
        if not f.exists():
            continue
        tf = tight / d / f"{split}.jsonl"
        data[d] = (read_predictions(f), read_predictions(tf) if tf.exists() else {})
    return data


def run(data, split, only_predicted, lam, g_iou, g_sam, beta) -> dict:
    per = {}
    for d, (preds, tights) in data.items():
        new = {k: apply(r, tights.get(k), lam, g_iou, g_sam, beta) for k, r in preds.items()}
        per[d] = score_dataset(d, split, new, only_predicted=only_predicted)
    return per


def tighten_dirs(data, out: Path, split: str, lam: float, g_iou: float, g_sam: float, beta: float):
    """Write the tightened predictions of ``load(...)`` data to ``out``."""
    for d, (preds, tights) in data.items():
        write_predictions(
            out / d / f"{split}.jsonl",
            (apply(r, tights.get(k), lam, g_iou, g_sam, beta) for k, r in preds.items()),
        )


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--pred", required=True, type=cache_dir)
    p.add_argument("--tight", required=True, type=cache_dir)
    p.add_argument("--out", type=cache_dir, default=None)
    p.add_argument("--split", default="valid")
    p.add_argument("--group", default="dev")
    p.add_argument("--lam", type=float, default=1.0)
    p.add_argument("--gate-iou", type=float, default=0.0)
    p.add_argument("--gate-sam", type=float, default=0.0)
    p.add_argument("--beta", type=float, default=0.0)
    p.add_argument("--sweep", default=None, help="name of a grid sweep scored on --split")
    p.add_argument("--only-predicted", action="store_true")
    p.add_argument("--lams", default="0.5,0.75,1")
    p.add_argument("--gates-iou", default="0,0.3,0.5,0.7")
    p.add_argument("--gates-sam", default="0,0.5,0.7")
    p.add_argument("--betas", default="0")
    args = p.parse_args()
    datasets = dataset_list(args.group)
    data = load(args.pred, args.tight, datasets, args.split)
    if args.sweep:
        rows = []
        base = run(data, args.split, args.only_predicted, 0.0, 2.0, 0.0, 0.0)
        sb = summarise(base)
        rows.append({"lam": 0, "gate_iou": None, "gate_sam": None, "beta": 0, **sb, "per": base})
        print(f"baseline: mAP {sb['mAP']:.2f} AP50 {sb['AP50']:.2f}", flush=True)
        fl = lambda s: [float(x) for x in s.split(",")]  # noqa: E731
        grid = itertools.product(
            fl(args.lams), fl(args.gates_iou), fl(args.gates_sam), fl(args.betas)
        )
        for lam, gi, gs, beta in grid:
            per = run(data, args.split, args.only_predicted, lam, gi, gs, beta)
            s = summarise(per)
            rows.append({"lam": lam, "gate_iou": gi, "gate_sam": gs, "beta": beta, **s, "per": per})
            print(
                f"lam {lam:.2f} g_iou {gi:.2f} g_sam {gs:.2f} beta {beta:.1f}: "
                f"mAP {s['mAP']:.2f} ({s['mAP'] - sb['mAP']:+.2f}) AP50 {s['AP50']:.2f} "
                + " ".join(f"{d[:6]} {100 * m['mAP']:.1f}" for d, m in per.items()),
                flush=True,
            )
        out = METRICS / "A" / f"sweep_{args.sweep}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(rows, indent=1))
        return
    assert args.out is not None, "--out is required without --sweep"
    tighten_dirs(data, args.out, args.split, args.lam, args.gate_iou, args.gate_sam, args.beta)
    print(f"wrote {len(data)} datasets to {args.out}")


if __name__ == "__main__":
    main()
