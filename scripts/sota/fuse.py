"""Fuse cached proposals of several detectors (CPU).

Per image and class, boxes of all sources are merged with weighted box fusion (WBF, Solovyev
et al. 2021) or kept as the union after per-source score scaling. Inputs and output use the
``propose.py`` jsonl format.

Usage: uv run python scripts/sota/fuse.py --src DIR1:W1 --src DIR2:W2 --out DIR
       --split valid --group dev [--method wbf|union] [--iou 0.6] [--skip 0.0]
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from evaluate import group, read_predictions


def iou_one(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    x0 = np.maximum(box[0], boxes[:, 0])
    y0 = np.maximum(box[1], boxes[:, 1])
    x1 = np.minimum(box[2], boxes[:, 2])
    y1 = np.minimum(box[3], boxes[:, 3])
    inter = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)
    a = (box[2] - box[0]) * (box[3] - box[1])
    b = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    return inter / np.maximum(a + b - inter, 1e-9)


def wbf(
    boxes: np.ndarray,
    scores: np.ndarray,
    src: np.ndarray,
    weights: np.ndarray,
    n_src: int,
    iou_thr: float,
    conf_type: str = "avg",
) -> tuple[np.ndarray, np.ndarray]:
    """WBF for one class. Scores are already multiplied by their source weight."""
    order = np.argsort(-scores)
    boxes, scores, src = boxes[order], scores[order], src[order]
    fused: list[np.ndarray] = []  # fused box per cluster
    members: list[list[int]] = []
    for i in range(len(boxes)):
        if fused:
            ious = iou_one(boxes[i], np.stack(fused))
            j = int(ious.argmax())
            if ious[j] > iou_thr:
                members[j].append(i)
                m = members[j]
                w = scores[m]
                if w.sum() <= 0:  # all-zero scores (e.g. verifier P(yes) = 0): plain mean, no NaN
                    w = np.ones(len(m))
                fused[j] = (boxes[m] * w[:, None]).sum(0) / w.sum()
                continue
        fused.append(boxes[i].copy())
        members.append([i])
    out_s = []
    for m in members:
        # one score per source (its best box), averaged over all sources: a box seen by
        # only one detector is down-weighted
        best = defaultdict(float)
        for k in m:
            best[src[k]] = max(best[src[k]], scores[k])
        out_s.append(sum(best.values()) / weights.sum())
    return np.array(fused).reshape(-1, 4), np.array(out_s)


def fuse_image(
    recs: list[dict | None], weights: np.ndarray, method: str, iou: float, max_det: int
) -> dict:
    by_cls = defaultdict(lambda: ([], [], []))
    for s, rec in enumerate(recs):
        if rec is None:
            continue
        for b, sc, lab in zip(rec["boxes"], rec["scores"], rec["labels"]):
            by_cls[lab][0].append(b)
            by_cls[lab][1].append(sc * weights[s])
            by_cls[lab][2].append(s)
    boxes, scores, labels = [], [], []
    for lab, (b, sc, s) in by_cls.items():
        b, sc, s = np.array(b, float), np.array(sc, float), np.array(s)
        if method == "wbf":
            b, sc = wbf(b, sc, s, weights, len(recs), iou)
        boxes += b.tolist()
        scores += sc.tolist()
        labels += [lab] * len(sc)
    order = np.argsort(-np.array(scores))[:max_det] if scores else []
    return {
        "boxes": [[round(v, 2) for v in boxes[i]] for i in order],
        "scores": [round(float(scores[i]), 5) for i in order],
        "labels": [labels[i] for i in order],
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--src", action="append", required=True, help="DIR:WEIGHT")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--split", default="valid")
    p.add_argument("--group", default="dev")
    p.add_argument("--method", default="wbf", choices=["wbf", "union"])
    p.add_argument("--iou", type=float, default=0.6)
    p.add_argument("--max-det", type=int, default=500)
    p.add_argument("--min-score", type=float, default=0.0, help="drop inputs below this")
    args = p.parse_args()
    srcs = [(Path(s.rsplit(":", 1)[0]), float(s.rsplit(":", 1)[1])) for s in args.src]
    weights = np.array([w for _, w in srcs])
    for dataset in group(args.group):
        files = [d / dataset / f"{args.split}.jsonl" for d, _ in srcs]
        if not all(f.exists() for f in files):
            print(f"skip {dataset}: missing source")
            continue
        preds = [read_predictions(f) for f in files]
        if args.min_score > 0:
            for pr in preds:
                for rec in pr.values():
                    keep = [i for i, s in enumerate(rec["scores"]) if s >= args.min_score]
                    for k in ("boxes", "scores", "labels"):
                        rec[k] = [rec[k][i] for i in keep]
        ids = sorted(set().union(*preds))
        lines = []
        for iid in ids:
            rec = fuse_image(
                [pr.get(iid) for pr in preds], weights, args.method, args.iou, args.max_det
            )
            lines.append(json.dumps({"image_id": iid, **rec}))
        dest = args.out / dataset / f"{args.split}.jsonl"
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
