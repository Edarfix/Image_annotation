"""Score predictions against a COCO file exactly like the benchmark: COCO box mAP@[.50:.95],
area "all", maxDets 500 (the precision array at maxDets=500; not COCOeval.summarize()).

  python tools/score.py --gt data/train/annotations.json --pred preds.jsonl [--all-images]

preds.jsonl: the output format of pipeline/predict.sh (one line per image:
{"file": ..., "boxes": [[x0,y0,x1,y1],...], "scores": [...], "labels": [class index]}).
By default only the images present in preds.jsonl are scored (handy for cross-validation folds);
--all-images scores every image of the COCO file (a missing image = no detection).
Prints mAP, AP50 and the per-class AP (classes without ground truth in the scored images: n/a).
"""

import argparse
import contextlib
import io
import json

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval


def score(gt: dict, preds: list, all_images: bool = False) -> dict:
    by_file = {p["file"]: p for p in preds}
    imgs = [im for im in gt["images"] if all_images or im["file_name"] in by_file]
    ids = {im["id"] for im in imgs}
    gtd = {
        "images": imgs,
        "categories": gt["categories"],
        "annotations": [a for a in gt["annotations"] if a["image_id"] in ids],
    }
    cats = [c["id"] for c in sorted(gt["categories"], key=lambda c: c["id"])]
    res = []
    for im in imgs:
        p = by_file.get(im["file_name"])
        if not p:
            continue
        for (x0, y0, x1, y1), s, lab in zip(p["boxes"], p["scores"], p["labels"]):
            res.append(
                {
                    "image_id": im["id"],
                    "category_id": cats[int(lab)],
                    "bbox": [x0, y0, x1 - x0, y1 - y0],
                    "score": float(s),
                }
            )
    names = {c["id"]: c["name"] for c in gt["categories"]}
    has_gt = {a["category_id"] for a in gtd["annotations"]}
    if not res or not gtd["annotations"]:
        return {"mAP": 0.0, "AP50": 0.0, "n_images": len(imgs), "per_class": {}}
    for k, a in enumerate(gtd["annotations"]):
        a.setdefault("id", k + 1)
        a.setdefault("iscrowd", 0)
        a.setdefault("area", a["bbox"][2] * a["bbox"][3])
    with contextlib.redirect_stdout(io.StringIO()):
        g = COCO()
        g.dataset = gtd
        g.createIndex()
        d = g.loadRes(res)
        ev = COCOeval(g, d, "bbox")
        ev.params.maxDets = [1, 10, 500]
        ev.evaluate()
        ev.accumulate()
    prec = ev.eval["precision"][:, :, :, 0, -1]

    def m(p):
        return float(p[p > -1].mean()) if (p > -1).any() else 0.0

    iou = ev.params.iouThrs
    return {
        "mAP": 100 * m(prec),
        "AP50": 100 * m(prec[np.isclose(iou, 0.5)]),
        "n_images": len(imgs),
        "per_class": {
            names[c]: (100 * m(prec[:, :, k]) if c in has_gt else None)
            for k, c in enumerate(ev.params.catIds)
        },
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", required=True)
    ap.add_argument("--pred", required=True)
    ap.add_argument("--all-images", action="store_true")
    ap.add_argument("--json", action="store_true", help="print the result as JSON")
    a = ap.parse_args()
    gt = json.load(open(a.gt))
    preds = [json.loads(x) for x in open(a.pred) if x.strip()]
    r = score(gt, preds, a.all_images)
    if a.json:
        print(json.dumps(r))
        return
    print(f"mAP {r['mAP']:.2f}  AP50 {r['AP50']:.2f}  ({r['n_images']} images)")
    for n, v in r["per_class"].items():
        print(f"  {n}: {'n/a' if v is None else f'{v:.1f}'}")


if __name__ == "__main__":
    main()
