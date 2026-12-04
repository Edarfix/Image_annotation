"""Draw boxes on an image for a visual check (then open the PNG with the Read tool).

  python tools/show.py IMAGE OUT.png [--pred preds.jsonl] [--gt data/train/annotations.json]
     [--min-score 0.3]
GT boxes in green, predictions in red with "label score"; class names from data/classes.json.
"""

import argparse
import json
import os

from PIL import Image, ImageDraw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("out")
    ap.add_argument("--pred")
    ap.add_argument("--gt")
    ap.add_argument("--min-score", type=float, default=0.3)
    ap.add_argument("--max-side", type=int, default=1280)
    a = ap.parse_args()
    here = os.path.dirname(os.path.abspath(__file__))
    names = json.load(open(os.path.join(here, "..", "data", "classes.json")))
    im = Image.open(a.image).convert("RGB")
    dr = ImageDraw.Draw(im)
    fn = os.path.basename(a.image)
    w = max(2, round(max(im.size) / 500))
    if a.gt:
        gt = json.load(open(a.gt))
        iid = {i["file_name"]: i["id"] for i in gt["images"]}.get(fn)
        for b in gt["annotations"]:
            if b["image_id"] == iid:
                x, y, bw, bh = b["bbox"]
                dr.rectangle([x, y, x + bw, y + bh], outline=(0, 220, 0), width=w)
                dr.text((x + 2, y + 2), names[b["category_id"]], fill=(0, 220, 0))
    if a.pred:
        for line in open(a.pred):
            p = json.loads(line)
            if p["file"] != fn:
                continue
            for bx, s, lab in zip(p["boxes"], p["scores"], p["labels"]):
                if s >= a.min_score:
                    dr.rectangle(bx, outline=(255, 0, 0), width=w)
                    dr.text((bx[0] + 2, bx[3] - 12), f"{names[int(lab)]} {s:.2f}", fill=(255, 0, 0))
    im.thumbnail((a.max_side, a.max_side))
    im.save(a.out)
    print(a.out, im.size)


if __name__ == "__main__":
    main()
