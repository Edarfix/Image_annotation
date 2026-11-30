"""Fuse cached proposals of several detectors (CPU).

Per image and class, boxes of all sources are merged with weighted box fusion (WBF, Solovyev
et al. 2021) or kept as the union after per-source score scaling. Inputs and output use the
prediction-cache format of ``common.py``.

Usage: python -m ovannot.rf100vl.fusion --src proposals/sam3:1 --src proposals/mmgdino_l:1
       --out fused/NAME --split valid --group dev [--method wbf|union] [--iou 0.6]
Directories are relative to ``cache/rf100vl`` (``common.cache_dir``).
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from ovannot.rf100vl.common import cache_dir, dataset_list, read_predictions, write_predictions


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
    return_members: bool = False,
) -> tuple:
    """WBF for one class. Scores are already multiplied by their source weight. With
    ``return_members``, also the indices (into the inputs) of the boxes of each fused box."""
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
    if return_members:
        return (
            np.array(fused).reshape(-1, 4),
            np.array(out_s),
            [[int(order[k]) for k in m] for m in members],
        )
    return np.array(fused).reshape(-1, 4), np.array(out_s)


def fuse_image(
    recs: list[dict | None], weights: np.ndarray, method: str, iou: float, max_det: int
) -> dict:
    by_cls = defaultdict(lambda: ([], [], []))
    for s, rec in enumerate(recs):
        if rec is None:
            continue
        for b, sc, lab in zip(rec["boxes"], rec["scores"], rec["labels"], strict=False):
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


def _fuse_dataset(task: tuple) -> str | None:
    """Fuse one dataset (a process-pool task); returns its name, or None if a source misses it."""
    srcs, out, split, dataset, method, iou, max_det, min_score = task
    files = [d / dataset / f"{split}.jsonl" for d, _ in srcs]
    if not all(f.exists() for f in files):
        print(f"skip {dataset}: missing source")
        return None
    weights = np.array([w for _, w in srcs])
    preds = [read_predictions(f) for f in files]
    if min_score > 0:
        for pr in preds:
            for rec in pr.values():
                keep = [i for i, s in enumerate(rec["scores"]) if s >= min_score]
                for k in ("boxes", "scores", "labels"):
                    rec[k] = [rec[k][i] for i in keep]
    ids = sorted(set().union(*preds))
    write_predictions(
        out / dataset / f"{split}.jsonl",
        (
            {
                "image_id": iid,
                **fuse_image([pr.get(iid) for pr in preds], weights, method, iou, max_det),
            }
            for iid in ids
        ),
    )
    return dataset


def fuse_dirs(
    srcs: list[tuple[Path, float]],
    out: Path,
    split: str,
    datasets: list[str],
    method: str = "wbf",
    iou: float = 0.6,
    max_det: int = 500,
    min_score: float = 0.0,
    jobs: int = 1,
) -> list[str]:
    """Fuse ``(directory, weight)`` sources dataset by dataset (``jobs`` processes); returns the
    datasets written (a dataset is skipped when one source misses it)."""
    tasks = [(srcs, out, split, d, method, iou, max_det, min_score) for d in datasets]
    if jobs > 1:
        with ProcessPoolExecutor(jobs) as pool:
            done = list(pool.map(_fuse_dataset, tasks))
    else:
        done = [_fuse_dataset(t) for t in tasks]
    return [d for d in done if d is not None]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--src", action="append", required=True, help="DIR:WEIGHT")
    p.add_argument("--out", required=True, type=cache_dir)
    p.add_argument("--split", default="valid")
    p.add_argument("--group", default="dev", help="all, dev, a,b,c or @file")
    p.add_argument("--method", default="wbf", choices=["wbf", "union"])
    p.add_argument("--iou", type=float, default=0.6)
    p.add_argument("--max-det", type=int, default=500)
    p.add_argument("--min-score", type=float, default=0.0, help="drop inputs below this")
    p.add_argument("--jobs", type=int, default=1, help="datasets fused in parallel")
    args = p.parse_args()
    srcs = [(cache_dir(s.rsplit(":", 1)[0]), float(s.rsplit(":", 1)[1])) for s in args.src]
    fuse_dirs(
        srcs,
        args.out,
        args.split,
        dataset_list(args.group),
        args.method,
        args.iou,
        args.max_det,
        args.min_score,
        args.jobs,
    )


if __name__ == "__main__":
    main()
