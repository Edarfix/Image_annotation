"""Turn a teacher pipeline's predictions on unlabelled images into COCO pseudo-labels (CPU).

Distillation, step 2 of 3: (1) the heavy teacher (e.g. `five` + 122B verifier) annotates the
`train` images, whose labels are never read; (2) this script keeps the teacher's boxes scored at
least ``--threshold`` (a global setting, tuned on the dev datasets only, D3); (3)
`ovannot.rf100vl.finetune --train-ann OUT --select none` trains the efficient student on them.

Usage: python -m ovannot.rf100vl.distill --pred fused/TEACHER --split train --group dev
       --threshold 0.3 --out DIR [--max-per-image 100]
Writes OUT/<dataset>/train.json: the split's images (from its COCO file) and the pseudo boxes,
with the dataset's category ids. The real annotations are dropped.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ovannot.rf100vl.common import cache_dir, coco, dataset_list, read_predictions


def pseudo_coco(dataset: str, split: str, pred: dict, threshold: float, cap: int) -> dict:
    split_coco = coco(dataset, split)
    cats = [c["id"] for c in sorted(split_coco["categories"], key=lambda c: c["id"])]
    anns = []
    for im in split_coco["images"]:
        rec = pred.get(f"{split}/{im['id']}")
        if not rec:
            continue
        kept = [i for i, s in enumerate(rec["scores"]) if s >= threshold][:cap]
        for i in kept:
            x0, y0, x1, y1 = rec["boxes"][i]
            anns.append(
                {
                    "id": len(anns) + 1,
                    "image_id": im["id"],
                    "category_id": cats[rec["labels"][i]],
                    "bbox": [x0, y0, x1 - x0, y1 - y0],
                    "area": (x1 - x0) * (y1 - y0),
                    "iscrowd": 0,
                    "score": rec["scores"][i],
                }
            )
    return {
        "images": split_coco["images"],
        "categories": split_coco["categories"],
        "annotations": anns,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--pred", required=True)
    p.add_argument("--split", default="train")
    p.add_argument("--group", default="dev")
    p.add_argument("--threshold", type=float, required=True)
    p.add_argument("--max-per-image", type=int, default=100)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    for dataset in dataset_list(a.group):
        pred = read_predictions(cache_dir(a.pred) / dataset / f"{a.split}.jsonl")
        coco = pseudo_coco(dataset, a.split, pred, a.threshold, a.max_per_image)
        dest = Path(a.out) / dataset / "train.json"
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(coco))
        n_im = len({x["image_id"] for x in coco["annotations"]})
        print(
            f"{dataset}: {len(coco['annotations'])} pseudo boxes "
            f"on {n_im}/{len(coco['images'])} images"
        )


if __name__ == "__main__":
    main()
