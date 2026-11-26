"""Fast, detailed RF100-VL detection evaluation for the limitation analyses (CPU, numpy).

A re-implementation of pycocotools ``COCOeval`` (bbox, area "all", maxDets 500 per image and
class, 10 IoU thresholds, 101 recall points), as used by ``scripts/sota/evaluate.py``; checked
equal per dataset by ``validate.py``. Unlike pycocotools it keeps, for every detection, its
per-threshold TP flag and its best IoU with same-class and other-class ground truth, so that:

- the mAP of any image subset is a cheap re-accumulation (matching is per image);
- oracle edits, TIDE-style error decomposition and recall ceilings reuse the same tables.

Predictions use the ``propose.py`` jsonl format (``image_id``, xyxy ``boxes``, ``scores``,
``labels`` = index into the categories sorted by id).
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
DATA = Path(os.environ.get("OVANNOT_DATA", ROOT / "data")) / "rf100vl"
CACHE = ROOT / "cache/sota"
OUT = ROOT / "research/rf100vl_sota/analysis"
IOU_THRS = np.linspace(0.5, 0.95, int(np.round((0.95 - 0.5) / 0.05)) + 1)
REC_THRS = np.linspace(0.0, 1.00, int(np.round((1.00 - 0.0) / 0.01)) + 1)
MAX_DET = 500

# Pipelines with full-test predictions (name -> directory under cache/sota).
PIPELINES = {
    "sam3": "proposals/sam3",
    "mmgdino_l": "proposals/mmgdino_l",
    "mmgdino_b": "proposals/mmgdino_b",
    "sam3_mx": "proposals/sam3_mx",
    "mmgdino_l_mx": "proposals/mmgdino_l_mx",
    "sam3_mx_self": "fused/sam3_mx_self",
    "mmgdino_l_mx_self": "fused/mmgdino_l_mx_self",
    "eff3": "fused/eff3",
    "five": "fused/five",
    "ft_b": "proposals/ft_mmgdino_b_v2",
    "ft_l": "proposals/ft_mmgdino_l_v2",
    "fs_bl": "fused/fs_bl_0.7",
    "fs_b_eff3": "fused/fs_b_eff3_4",
    "fs_bl_five": "fused/fs_bl_five",
}
ZS_RAW = ["sam3", "mmgdino_l", "mmgdino_b", "sam3_mx", "mmgdino_l_mx"]  # five's sources
FEW_SHOT = {"ft_b", "ft_l", "fs_bl", "fs_b_eff3", "fs_bl_five"}


def datasets() -> list[str]:
    return (ROOT / "research/rf100vl_sota/lists/all.txt").read_text().split()


def domains() -> dict[str, str]:
    return json.loads((ROOT / "datasets/rf100vl/domains.json").read_text())["domains"]


@dataclass
class GT:
    keys: list[str]  # "test/<id>" in COCO image order sorted by id
    names: list[str]  # category names, sorted by category id (= prediction label index)
    img: np.ndarray  # (G,) image index
    cls: np.ndarray  # (G,) class index
    box: np.ndarray  # (G, 4) xywh
    wh: np.ndarray  # (n_img, 2) image width, height


def load_gt(dataset: str, split: str = "test") -> GT:
    coco = json.loads((DATA / dataset / split / "_annotations.coco.json").read_text())
    cats = sorted(coco["categories"], key=lambda c: c["id"])
    cid = {c["id"]: k for k, c in enumerate(cats)}
    imgs = sorted(coco["images"], key=lambda i: i["id"])
    iid = {im["id"]: k for k, im in enumerate(imgs)}
    anns = coco["annotations"]
    return GT(
        keys=[f"{split}/{im['id']}" for im in imgs],
        names=[c["name"] for c in cats],
        img=np.array([iid[a["image_id"]] for a in anns], dtype=np.int64),
        cls=np.array([cid[a["category_id"]] for a in anns], dtype=np.int64),
        box=np.array([a["bbox"] for a in anns], dtype=np.float64).reshape(-1, 4),
        wh=np.array([[im["width"], im["height"]] for im in imgs], dtype=np.float64),
    )


@dataclass
class Pred:
    img: np.ndarray  # (D,) image index
    cls: np.ndarray
    score: np.ndarray
    box: np.ndarray  # (D, 4) xywh


def load_pred(path: Path, gt: GT) -> Pred:
    """Predictions of one dataset, in jsonl order, restricted to the GT images."""
    index = {k: i for i, k in enumerate(gt.keys)}
    img, cls, score, box = [], [], [], []
    if path.exists():
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            i = index.get(rec["image_id"])
            if i is None or not rec["boxes"]:
                continue
            n = len(rec["boxes"])
            img.append(np.full(n, i))
            cls.append(np.asarray(rec["labels"], dtype=np.int64))
            score.append(np.asarray(rec["scores"], dtype=np.float64))
            box.append(np.asarray(rec["boxes"], dtype=np.float64).reshape(-1, 4))
    if not img:
        return Pred(np.zeros(0, int), np.zeros(0, int), np.zeros(0), np.zeros((0, 4)))
    b = np.concatenate(box)
    b[:, 2:] -= b[:, :2]  # xyxy -> xywh, as evaluate.py does
    return Pred(np.concatenate(img), np.concatenate(cls), np.concatenate(score), b)


def pipeline_path(name: str, dataset: str, split: str = "test") -> Path:
    d = PIPELINES.get(name, name)
    return CACHE / d / dataset / f"{split}.jsonl"


def iou_xywh(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU matrix (len(a), len(b)) of xywh boxes, as pycocotools' bbIou (no +1, no crowd)."""
    ax1, ay1 = a[:, 0] + a[:, 2], a[:, 1] + a[:, 3]
    bx1, by1 = b[:, 0] + b[:, 2], b[:, 1] + b[:, 3]
    iw = np.minimum(ax1[:, None], bx1[None]) - np.maximum(a[:, None, 0], b[None, :, 0])
    ih = np.minimum(ay1[:, None], by1[None]) - np.maximum(a[:, None, 1], b[None, :, 1])
    inter = np.where((iw > 0) & (ih > 0), iw * ih, 0.0)
    union = (a[:, 2] * a[:, 3])[:, None] + (b[:, 2] * b[:, 3])[None] - inter
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(union > 0, inter / union, 0.0)


@dataclass
class Evaluated:
    """Detections after per image-class sorting and truncation, with their match results."""

    gt: GT
    img: np.ndarray
    cls: np.ndarray
    score: np.ndarray
    box: np.ndarray
    tp: np.ndarray  # (D, 10) bool, COCO matching per IoU threshold
    match: np.ndarray  # (D,) GT index matched at IoU 0.5, or -1
    iou_same: np.ndarray  # (D,) best IoU with a same-class GT of the image
    arg_same: np.ndarray  # (D,) its GT index or -1
    iou_other: np.ndarray  # (D,) best IoU with an other-class GT of the image
    arg_other: np.ndarray
    rank: np.ndarray  # (D,) rank of the detection within its image by score (0 = best)
    gt_matched: np.ndarray  # (G,) bool, matched by a TP at IoU 0.5


def evaluate(gt: GT, pred: Pred) -> Evaluated:
    n_img = len(gt.keys)
    # pycocotools: per image and class, dts sorted by -score (mergesort, input order) and
    # truncated to maxDets[-1]; then images are concatenated in id order.
    order = np.lexsort((np.arange(len(pred.score)), -pred.score, pred.cls, pred.img))
    img, cls, score, box = pred.img[order], pred.cls[order], pred.score[order], pred.box[order]
    keep = np.ones(len(img), bool)
    if len(img):
        grp = np.r_[True, (img[1:] != img[:-1]) | (cls[1:] != cls[:-1])]
        start = np.maximum.accumulate(np.where(grp, np.arange(len(img)), 0))
        keep = (np.arange(len(img)) - start) < MAX_DET
    img, cls, score, box = img[keep], cls[keep], score[keep], box[keep]
    D, G, T = len(img), len(gt.img), len(IOU_THRS)
    tp = np.zeros((D, T), bool)
    match = np.full(D, -1)
    iou_same, iou_other = np.zeros(D), np.zeros(D)
    arg_same, arg_other = np.full(D, -1), np.full(D, -1)
    rank = np.zeros(D, dtype=np.int64)
    gt_matched = np.zeros(G, bool)
    d_bounds = np.searchsorted(img, np.arange(n_img + 1))
    g_order = np.argsort(gt.img, kind="stable")
    g_bounds = np.searchsorted(gt.img[g_order], np.arange(n_img + 1))
    for i in range(n_img):
        d0, d1 = d_bounds[i], d_bounds[i + 1]
        gi = g_order[g_bounds[i] : g_bounds[i + 1]]
        if d1 > d0:
            s = score[d0:d1]
            rank[d0:d1] = np.argsort(np.argsort(-s, kind="stable"), kind="stable")
        if d1 == d0 or len(gi) == 0:
            continue
        ious = iou_xywh(box[d0:d1], gt.box[gi])
        same = cls[d0:d1, None] == gt.cls[gi][None]
        a = np.where(same, ious, -1.0)
        k = a.argmax(1)
        iou_same[d0:d1] = np.maximum(a[np.arange(d1 - d0), k], 0)
        arg_same[d0:d1] = np.where(a[np.arange(d1 - d0), k] >= 0, gi[k], -1)
        b = np.where(~same, ious, -1.0)
        k = b.argmax(1)
        iou_other[d0:d1] = np.maximum(b[np.arange(d1 - d0), k], 0)
        arg_other[d0:d1] = np.where(b[np.arange(d1 - d0), k] >= 0, gi[k], -1)
        for c in np.unique(cls[d0:d1]):
            dd = np.nonzero(cls[d0:d1] == c)[0]
            gg = np.nonzero(gt.cls[gi] == c)[0]
            if len(gg) == 0:
                continue
            sub = ious[np.ix_(dd, gg)]
            cand = np.nonzero(sub.max(1) >= IOU_THRS[0])[0]
            for t, thr in enumerate(IOU_THRS):
                taken = np.zeros(len(gg), bool)
                for j in cand:
                    row = np.where(taken, -1.0, sub[j])
                    m = row.argmax()
                    if row[m] >= min(thr, 1 - 1e-10):
                        taken[m] = True
                        tp[d0 + dd[j], t] = True
                        if t == 0:
                            match[d0 + dd[j]] = gi[gg[m]]
                            gt_matched[gi[gg[m]]] = True
    return Evaluated(
        gt,
        img,
        cls,
        score,
        box,
        tp,
        match,
        iou_same,
        arg_same,
        iou_other,
        arg_other,
        rank,
        gt_matched,
    )


def precision_curve(score: np.ndarray, tp: np.ndarray, npig: int) -> np.ndarray:
    """COCO interpolated precision (T, 101) of one class; dets already in image order."""
    T = tp.shape[1]
    q = np.zeros((T, len(REC_THRS)))
    if len(score) == 0:
        return q
    o = np.argsort(-score, kind="mergesort")
    tps = tp[o]
    tp_sum = np.cumsum(tps, 0).astype(float)
    fp_sum = np.cumsum(~tps, 0).astype(float)
    rc = tp_sum / npig
    pr = tp_sum / (fp_sum + tp_sum + np.spacing(1))
    pr = np.maximum.accumulate(pr[::-1], 0)[::-1]
    for t in range(T):
        inds = np.searchsorted(rc[:, t], REC_THRS, side="left")
        ok = inds < len(score)
        q[t, ok] = pr[inds[ok], t]
    return q


def class_ap(ev: Evaluated, images: np.ndarray | None = None) -> dict[int, np.ndarray]:
    """{class: (T, 101) precision} for the classes with GT in ``images`` (all if None)."""
    gsel = np.ones(len(ev.gt.img), bool) if images is None else np.isin(ev.gt.img, images)
    dsel = np.ones(len(ev.img), bool) if images is None else np.isin(ev.img, images)
    npig = np.bincount(ev.gt.cls[gsel], minlength=len(ev.gt.names))
    out = {}
    for c in np.nonzero(npig)[0]:
        m = dsel & (ev.cls == c)
        out[int(c)] = precision_curve(ev.score[m], ev.tp[m], int(npig[c]))
    return out


def summary(ev: Evaluated, images: np.ndarray | None = None) -> dict:
    """mAP, AP50, AP75 and per-class AP of a dataset (classes without GT are skipped)."""
    pc = class_ap(ev, images)
    if not pc or len(ev.img) == 0:
        return {"mAP": 0.0, "AP50": 0.0, "AP75": 0.0, "per_class": {c: 0.0 for c in pc}}
    q = np.stack(list(pc.values()))  # (K, T, R)
    return {
        "mAP": float(q.mean()),
        "AP50": float(q[:, 0].mean()),
        "AP75": float(q[:, 5].mean()),
        "per_class": {c: float(v.mean()) for c, v in pc.items()},
    }


def per_image_tables(ev: Evaluated) -> dict:
    """Compact per-class tables for fast subset re-accumulation (bootstraps)."""
    out = {}
    for c in range(len(ev.gt.names)):
        m = ev.cls == c
        out[c] = (ev.img[m], ev.score[m], ev.tp[m])
    ngt = np.zeros((len(ev.gt.keys), len(ev.gt.names)), dtype=np.int64)
    np.add.at(ngt, (ev.gt.img, ev.gt.cls), 1)
    return {"cls": out, "ngt": ngt}


def subset_map(tables: dict, images: np.ndarray) -> float:
    """mAP on an image multiset (indices may repeat: bootstrap resampling)."""
    ngt = tables["ngt"][images].sum(0)
    if ngt.sum() == 0:
        return 0.0
    qs = []
    for c in np.nonzero(ngt)[0]:
        img, s, tp = tables["cls"][c]
        if len(img):
            # repeated images: each copy contributes its detections again
            pos = {}
            for k, i in enumerate(images):
                pos.setdefault(i, []).append(k)
            sel, order = [], []
            for i in np.unique(images):
                idx = np.nonzero(img == i)[0]
                for k in pos[i]:
                    sel.append(idx)
                    order.append(np.full(len(idx), k))
            if sel:
                sel = np.concatenate(sel)
                order = np.concatenate(order)
                o = np.argsort(order, kind="stable")
                sel = sel[o]
            else:
                sel = np.zeros(0, int)
            qs.append(precision_curve(s[sel], tp[sel], int(ngt[c])))
        else:
            qs.append(np.zeros((len(IOU_THRS), len(REC_THRS))))
    return float(np.mean(qs)) if qs else 0.0
