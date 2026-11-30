"""Per-image scores of the report's example images, with the frozen evaluation (CPU).

For each example image of ``EXAMPLES`` (the seven images of REPORT_FULL §1) this scores, on that
image alone and with ``ovannot.eval.detection.coco_map`` (official protocol, maxDets 500):

- the three pipelines of ``PIPES`` (every box of their cache, up to 500);
- the pipeline with its *fragments merged*: same-class boxes of its top N that lie mostly inside
  one ground-truth box (>= 80% of their area) without matching it (IoU < 0.5) are replaced by their
  union, scored like the best of them. It measures what COCO's one-box-per-object rule costs when
  a pipeline splits an object in pieces (diagnostic, not a pipeline);
- synthetic variants of the ground truth (score 1 per box), to show what the metric rewards:
  the ground truth itself, every box shifted to IoU 0.8 / 0.6 with its true box, one box removed,
  one false positive (a ground-truth box shifted by its own width) ranked first or last.

Each entry gives mAP@[.50:.95], AP50, AP75, the AP at each of the 10 IoU thresholds, the AP per
class, and for the pipelines the top-N boxes (N = number of ground-truth boxes, clipped to
[3, 40], as in the figures) with their score, best IoU and match status at IoU 0.5.

Per-image AP is the AP of the classes present in this image's ground truth: a box of a class
absent from the image costs nothing here, while on the dataset it is a false positive of that
class. The dataset mAP pools every image of the class before ranking, so it is not the mean of
per-image numbers.

Usage: python -m ovannot.rf100vl.analysis.image_scores
Writes results/analysis/example_scores.json.
"""

from __future__ import annotations

import contextlib
import io
import json
from copy import deepcopy

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from ovannot.core.coco_io import load_coco
from ovannot.eval.detection import MAX_DETS, coco_map, restrict_coco
from ovannot.paths import data_root
from ovannot.rf100vl.common import CACHE, ROOT, read_predictions
from ovannot.utils.boxes import iou_matrix

EXAMPLES = [  # REPORT_FULL §1.3: one test image per domain, all in mt2
    ("zebrasatasturias", "test/16"),
    ("invoice-processing", "test/6"),
    ("aquarium-combined", "test/61"),
    ("aircraft-turnaround-dataset", "test/6"),
    ("dentalai", "test/121"),
    ("everdaynew", "test/1"),
    ("actions", "test/205"),
    ("mahjong", "test/191"),  # REPORT_FULL §3.2 (with everdaynew test/1)
]
PIPES = {  # label -> cache folder under cache/rf100vl
    "SAM 3": "proposals/sam3",
    "sam3_mx": "fused/sam3_mx_self",
    "five": "fused/five",
    "top (27.68)": "A/top_q122_4way",
}
OUT = ROOT / "results" / "analysis" / "example_scores.json"
INSIDE = 0.8  # fragment: >= 80% of the box area inside one ground-truth box


def per_threshold(coco: dict, results: list[dict]) -> tuple[list[float], dict[str, list[float]]]:
    """AP at each IoU threshold (mean over classes) and per class, read from the same COCOeval
    precision array as ``coco_map`` (maxDets 500)."""
    names = {c["id"]: c["name"] for c in coco["categories"]}
    has_gt = {a["category_id"] for a in coco["annotations"]}
    if not results:
        return [0.0] * 10, {names[c]: [0.0] * 10 for c in sorted(has_gt)}
    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO()
        gt.dataset = deepcopy(coco)
        gt.createIndex()
        ev = COCOeval(gt, gt.loadRes(deepcopy(results)), "bbox")
        ev.params.maxDets = list(MAX_DETS)
        ev.evaluate()
        ev.accumulate()
    p = ev.eval["precision"][:, :, :, 0, -1]  # [IoU thresholds, recall points, classes]

    def ap(x: np.ndarray) -> float:
        return float(x[x > -1].mean()) if (x > -1).any() else 0.0

    by_t = [ap(p[t]) for t in range(p.shape[0])]
    by_cls = {
        names[c]: [ap(p[t, :, k]) for t in range(p.shape[0])]
        for k, c in enumerate(ev.params.catIds)
        if c in has_gt
    }
    return by_t, by_cls


def score(coco: dict, results: list[dict]) -> dict:
    m = coco_map(coco, results)
    by_t, by_cls = per_threshold(coco, results)
    assert abs(np.mean(by_t) - m["mAP"]) < 1e-9 or not results, (np.mean(by_t), m["mAP"])
    return {
        "mAP": 100 * m["mAP"],
        "AP50": 100 * m["AP50"],
        "AP75": 100 * m["AP75"],
        "AP_by_iou": [100 * x for x in by_t],
        "AP_by_class": {k: 100 * v for k, v in m["per_class_AP"].items() if v is not None},
        "AP_by_class_iou": {k: [100 * x for x in v] for k, v in by_cls.items()},
        "n_boxes": len(results),
    }


def as_results(img_id: int, cats: list[int], boxes, scores, labels) -> list[dict]:
    return [
        {
            "image_id": img_id,
            "category_id": cats[int(lab)],
            "bbox": [float(x0), float(y0), float(x1 - x0), float(y1 - y0)],
            "score": float(s),
        }
        for (x0, y0, x1, y1), s, lab in zip(boxes, scores, labels, strict=True)
    ]


def match(boxes: np.ndarray, labels: np.ndarray, gtb: np.ndarray, gtl: np.ndarray) -> list[str]:
    """Status at IoU 0.5 of score-sorted boxes, as the report figures colour them
    (``viz.match``): tp, dup (same-class box already taken), cls (other class only), fp."""
    m = iou_matrix(boxes, gtb) if len(gtb) and len(boxes) else np.zeros((len(boxes), len(gtb)))
    used, out = np.zeros(len(gtb), bool), []
    for i in range(len(boxes)):
        same = np.where((gtl == labels[i]) & ~used, m[i], 0.0)
        j = int(np.argmax(same)) if len(gtb) else -1
        if j >= 0 and same[j] >= 0.5:
            used[j] = True
            out.append("tp")
        elif len(gtb) and np.where(gtl == labels[i], m[i], 0.0).max() >= 0.5:
            out.append("dup")
        elif len(gtb) and m[i].max() >= 0.5:
            out.append("cls")
        else:
            out.append("fp")
    return out


def inside(boxes: np.ndarray, gtb: np.ndarray) -> np.ndarray:
    """(N, M) fraction of each box's area that lies inside each ground-truth box."""
    x0 = np.maximum(boxes[:, None, 0], gtb[None, :, 0])
    y0 = np.maximum(boxes[:, None, 1], gtb[None, :, 1])
    x1 = np.minimum(boxes[:, None, 2], gtb[None, :, 2])
    y1 = np.minimum(boxes[:, None, 3], gtb[None, :, 3])
    inter = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    return inter / np.maximum(area[:, None], 1e-9)


def merge_fragments(boxes, scores, labels, gtb, gtl, n: int) -> tuple[list, list[dict]]:
    """Same-class fragments of one ground-truth box among the top ``n`` -> their union."""
    order = np.argsort(-scores, kind="stable")
    boxes, scores, labels = boxes[order], scores[order], labels[order]
    k = min(n, len(boxes))
    if not len(gtb) or not k:
        return [boxes, scores, labels], []
    io_ = iou_matrix(boxes[:k], gtb)
    ins = inside(boxes[:k], gtb)
    groups: dict[int, list[int]] = {}
    for i in range(k):
        cand = [j for j in range(len(gtb)) if gtl[j] == labels[i] and ins[i, j] >= INSIDE]
        if cand and io_[i, cand].max() < 0.5:
            j = max(cand, key=lambda j: ins[i, j])
            groups.setdefault(j, []).append(i)
    drop, new, merged = set(), [], []
    for j, idx in groups.items():
        if len(idx) < 2:
            continue
        u = [
            float(boxes[idx, 0].min()),
            float(boxes[idx, 1].min()),
            float(boxes[idx, 2].max()),
            float(boxes[idx, 3].max()),
        ]
        drop.update(idx)
        new.append((u, float(scores[idx].max()), int(labels[idx[0]])))
        merged.append(
            {
                "gt_box": [float(x) for x in gtb[j]],
                "ranks": [i + 1 for i in idx],
                "iou_each": [float(io_[i, j]) for i in idx],
                "iou_union": float(iou_matrix(np.array([u]), gtb[j : j + 1])[0, 0]),
            }
        )
    keep = [i for i in range(len(boxes)) if i not in drop]
    b = np.concatenate([boxes[keep], np.array([x[0] for x in new]).reshape(-1, 4)])
    s = np.concatenate([scores[keep], np.array([x[1] for x in new])])
    lab = np.concatenate([labels[keep], np.array([x[2] for x in new], dtype=int)])
    return [b, s, lab], merged


def shift_to_iou(b: np.ndarray, target: float) -> np.ndarray:
    """Each box moved horizontally so that its IoU with itself is ``target``:
    (w - d) / (w + d) = target -> d = w (1 - target) / (1 + target)."""
    d = (b[:, 2] - b[:, 0]) * (1 - target) / (1 + target)
    return b + np.stack([d, np.zeros_like(d), d, np.zeros_like(d)], 1)


def image_entry(ds: str, iid: str) -> dict:
    split, n = iid.split("/")
    coco_all = load_coco(data_root() / "rf100vl" / ds / split / "_annotations.coco.json")
    coco = restrict_coco(coco_all, [int(n)])
    cats = [c["id"] for c in sorted(coco["categories"], key=lambda c: c["id"])]
    cat_index = {c: i for i, c in enumerate(cats)}
    names = [c["name"] for c in sorted(coco["categories"], key=lambda c: c["id"])]
    anns = coco["annotations"]
    gtb = np.array([[a["bbox"][0], a["bbox"][1], a["bbox"][0] + a["bbox"][2],
                     a["bbox"][1] + a["bbox"][3]] for a in anns], float).reshape(-1, 4)  # fmt: skip
    gtl = np.array([cat_index[a["category_id"]] for a in anns], dtype=int)
    ones = np.ones(len(gtl))
    n_top = int(np.clip(len(gtl), 3, 40))
    img = int(n)

    def res(b, s, lab):
        return as_results(img, cats, b, s, lab)

    big = int(np.argmax((gtb[:, 2] - gtb[:, 0]) * (gtb[:, 3] - gtb[:, 1])))
    fp_box = gtb[big] + np.array([1, 0, 1, 0]) * (gtb[big, 2] - gtb[big, 0])  # IoU 0 with it
    keep = [i for i in range(len(gtl)) if i != big]
    variants = {
        "GT as prediction": res(gtb, ones, gtl),
        "GT, every box shifted to IoU 0.8": res(shift_to_iou(gtb, 0.8), ones, gtl),
        "GT, every box shifted to IoU 0.6": res(shift_to_iou(gtb, 0.6), ones, gtl),
        "GT minus its largest box": res(gtb[keep], ones[keep], gtl[keep]),
        "GT + 1 false positive ranked first": res(
            np.vstack([gtb, fp_box]), np.append(ones, 2.0), np.append(gtl, gtl[big])
        ),
        "GT + 1 false positive ranked last": res(
            np.vstack([gtb, fp_box]), np.append(ones, 0.5), np.append(gtl, gtl[big])
        ),
    }
    out = {
        "dataset": ds,
        "image_id": iid,
        "classes": names,
        "gt_counts": {names[k]: int((gtl == k).sum()) for k in sorted(set(gtl.tolist()))},
        "n_top": n_top,
        "gt_variants": {k: score(coco, v) for k, v in variants.items()},
        "pipelines": {},
    }
    for label, path in PIPES.items():
        rec = read_predictions(CACHE / path / ds / f"{split}.jsonl").get(iid)
        if rec is None:
            out["pipelines"][label] = None
            continue
        b = np.asarray(rec["boxes"], float).reshape(-1, 4)
        s = np.asarray(rec["scores"], float)
        lab = np.asarray(rec["labels"], int)
        entry = score(coco, res(b, s, lab))
        o = np.argsort(-s, kind="stable")[:n_top]
        tb, ts, tl = b[o], s[o], lab[o]
        m = iou_matrix(tb, gtb) if len(gtb) else np.zeros((len(tb), 0))
        ins = inside(tb, gtb) if len(gtb) else np.zeros((len(tb), 0))
        st = match(tb, tl, gtb, gtl)
        entry["top"] = [
            {
                "rank": r + 1,
                "label": names[tl[r]],
                "score": float(ts[r]),
                "status": st[r],
                "best_iou": float(m[r].max()) if len(gtb) else 0.0,
                "best_iou_class": names[gtl[int(m[r].argmax())]] if len(gtb) else None,
                "best_iou_same_class": float(np.where(gtl == tl[r], m[r], 0).max())
                if len(gtb)
                else 0.0,
                "max_inside_gt": float(ins[r].max()) if len(gtb) else 0.0,
            }
            for r in range(len(tb))
        ]
        (mb, ms, ml), merged = merge_fragments(b, s, lab, gtb, gtl, n_top)
        if merged:
            entry["fragments_merged"] = {"merged": merged, **score(coco, res(mb, ms, ml))}
        out["pipelines"][label] = entry
    return out


def main() -> None:
    out = {
        "_comment": __doc__.split("\n\n")[0],
        "pipelines": PIPES,
        "images": {f"{ds}/{iid}": image_entry(ds, iid) for ds, iid in EXAMPLES},
    }
    OUT.write_text(json.dumps(out, indent=1))
    for k, v in out["images"].items():
        row = {p: (round(e["mAP"], 1) if e else None) for p, e in v["pipelines"].items()}
        print(k, row, {g: round(e["mAP"], 1) for g, e in v["gt_variants"].items()})
    print("wrote", OUT)


if __name__ == "__main__":
    main()
