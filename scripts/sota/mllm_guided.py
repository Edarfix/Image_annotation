"""MLLM-guided re-scoring of a dense detector run (workstream B, round 2; CPU, no model call).

WBF of `five` with MLLM boxes averages the coordinates of a matched pair, so the loose MLLM box
loosens the tighter detector box, and a box seen by one source only is down-weighted. Here the
detector boxes are kept as they are (coordinates untouched) and only their scores change:

- per image and class, each MLLM box (score m) is matched to detector boxes with IoU >= ``t``;
  ``--one2one``: only its best-IoU detector box (greedy, by MLLM score) gets it; otherwise every
  detector box above ``t`` does (q = max m over its matches);
- detector box score s -> ``(1 - a) * s + a * q`` (q = 0 when unmatched);
- MLLM boxes that match no detector box are added with score ``g * m`` (g = 0 drops them).

Grid mode (``--grid``) prints dev mAP over a grid of (t, a, g); otherwise writes ``--out``.

Usage: python3 mllm_guided.py --det cache/sota/fused/devA_five_mx --mllm cache/sota/proposals/mllm_X
       --split valid --group dev [--images LIST] --grid
       python3 mllm_guided.py ... --t 0.5 --a 0.5 --g 0.5 --out cache/sota/fused/X
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
from evaluate import group, read_predictions, score_dataset, summarise


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    x0 = np.maximum(a[:, None, 0], b[None, :, 0])
    y0 = np.maximum(a[:, None, 1], b[None, :, 1])
    x1 = np.minimum(a[:, None, 2], b[None, :, 2])
    y1 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    bb = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(aa[:, None] + bb[None, :] - inter, 1e-9)


def prepare(det: dict, mllm: dict) -> dict:
    """Per image: detector arrays + per-class IoU matrices with the MLLM boxes."""
    out = {}
    for iid, rec in det.items():
        m = mllm.get(iid, {"boxes": [], "scores": [], "labels": []})
        db = np.array(rec["boxes"], float).reshape(-1, 4)
        dl = np.array(rec["labels"], int)
        mb = np.array(m["boxes"], float).reshape(-1, 4)
        ml = np.array(m["labels"], int)
        ms = np.array(m["scores"], float)
        pairs = []
        for c in set(ml.tolist()):
            di, mi = np.where(dl == c)[0], np.where(ml == c)[0]
            ious = iou_matrix(mb[mi], db[di]) if len(di) else np.zeros((len(mi), 0))
            pairs.append((di, mi, ious))
        out[iid] = (rec, np.array(rec["scores"], float), mb, ms, ml, pairs)
    return out


def guided(prep: dict, t: float, a: float, g: float, one2one: bool) -> dict:
    res = {}
    for iid, (rec, s, mb, ms, ml, pairs) in prep.items():
        q = np.zeros(len(s))
        extra_b, extra_s, extra_l = [], [], []
        for di, mi, ious in pairs:
            taken = np.zeros(len(di), bool)
            for r in np.argsort(-ms[mi]):
                row = ious[r] if len(di) else np.zeros(0)
                hit = row >= t
                if one2one:
                    cand = np.where(hit & ~taken)[0]
                    if len(cand):
                        j = cand[np.argmax(row[cand])]
                        taken[j] = True
                        q[di[j]] = max(q[di[j]], ms[mi[r]])
                elif hit.any():
                    q[di[hit]] = np.maximum(q[di[hit]], ms[mi[r]])
                if not hit.any() and g > 0:
                    extra_b.append(mb[mi[r]].tolist())
                    extra_s.append(g * ms[mi[r]])
                    extra_l.append(int(ml[mi[r]]))
        ns = (1 - a) * s + a * q
        boxes = list(rec["boxes"]) + extra_b
        scores = ns.tolist() + extra_s
        labels = list(rec["labels"]) + extra_l
        order = sorted(range(len(scores)), key=lambda i: -scores[i])[:500]
        res[iid] = {
            "image_id": iid,
            "boxes": [boxes[i] for i in order],
            "scores": [round(scores[i], 6) for i in order],
            "labels": [labels[i] for i in order],
        }
    return res


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--det", required=True, type=Path)
    p.add_argument("--mllm", required=True, type=Path)
    p.add_argument("--split", default="valid")
    p.add_argument("--group", default="dev")
    p.add_argument("--images", type=Path, default=None)
    p.add_argument("--t", type=float, default=0.5)
    p.add_argument("--a", type=float, default=0.5)
    p.add_argument("--g", type=float, default=0.5)
    p.add_argument("--one2one", action="store_true")
    p.add_argument("--grid", action="store_true")
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()
    subset = json.loads(args.images.read_text()) if args.images else None
    data = {}
    for d in group(args.group):
        f, m = args.det / d / f"{args.split}.jsonl", args.mllm / d / f"{args.split}.jsonl"
        if not f.exists() or (subset is not None and d not in subset):
            continue
        det = read_predictions(f)
        if subset is not None:
            keep = set(subset[d])
            det = {k: v for k, v in det.items() if k in keep}
        data[d] = prepare(det, read_predictions(m) if m.exists() else {})
    if args.grid:
        grid = list(itertools.product((0.3, 0.5, 0.7), (0.3, 0.5, 0.7, 0.9), (0.0, 0.3, 0.6, 1.0), (False, True)))
    else:
        grid = [(args.t, args.a, args.g, args.one2one)]
    for t, a, g, o in grid:
        per = {
            d: score_dataset(d, args.split, guided(pr, t, a, g, o), images=subset[d] if subset else None)
            for d, pr in data.items()
        }
        s = summarise(per)
        print(f"t {t:.2f} a {a:.2f} g {g:.2f} o2o {int(o)}: mAP {s['mAP']:.2f} AP50 {s['AP50']:.2f}", flush=True)
    if args.out and not args.grid:
        for d, pr in data.items():
            dest = args.out / d / f"{args.split}.jsonl"
            dest.parent.mkdir(parents=True, exist_ok=True)
            res = guided(pr, args.t, args.a, args.g, args.one2one)
            dest.write_text("".join(json.dumps(r) + "\n" for r in res.values()))


if __name__ == "__main__":
    main()
