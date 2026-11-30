"""Box tightening with SAM 3's interactive head: one box prompt per cached box (GPU, container).

For the top-K boxes (by score) of every image of a ``propose.py`` / ``fuse.py`` jsonl, SAM 3's
tracker/interactive model (``Sam3TrackerModel``, same facebook/sam3 checkpoint as ``propose.py
sam3``) segments the object inside the box (single-mask output, as for box prompts in SAM). The
mask logits are upsampled to the image (longest side capped at ``--max-side``) and the tight box
is the extent of ``logit > 0``. Nothing is decided here: ``tighten_apply.py`` (CPU) applies a
policy calibrated on dev.

Output ``<out>/<dataset>/<split>.jsonl``: ``{"image_id", "idx": [...], "tbox": [[x0,y0,x1,y1] |
null], "iou": [...], "obj": [...]}`` where ``idx`` are indices into the input record's boxes,
``tbox`` the mask box (null when the mask is empty), ``iou`` SAM's predicted mask IoU and ``obj``
its object-score logit.

Usage: python tighten.py --pred DIR --out DIR --split valid --datasets a,b|@file [--topk 100]
       [--shard i/n] [--limit N]
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from ovannot.rf100vl.propose import SAM3_SNAP, images, load_rgb


class Tightener:
    def __init__(self, device: str, chunk: int, max_side: int) -> None:
        from transformers import Sam3TrackerModel, Sam3TrackerProcessor

        self.model = Sam3TrackerModel.from_pretrained(SAM3_SNAP, torch_dtype=torch.bfloat16)
        self.model = self.model.to(device).eval()
        self.proc = Sam3TrackerProcessor.from_pretrained(SAM3_SNAP)
        self.device, self.chunk, self.max_side = device, chunk, max_side

    @torch.inference_mode()
    def __call__(self, image, boxes: list[list[float]]) -> tuple[list, list, list]:
        w, h = image.size
        if not boxes:
            return [], [], []
        pix = self.proc(images=image, return_tensors="pt").pixel_values.to(self.device)
        emb = self.model.get_image_embeddings(pix.to(torch.bfloat16))
        s = min(1.0, self.max_side / max(w, h))
        hs, ws = max(1, round(h * s)), max(1, round(w * s))
        tboxes, ious, objs = [], [], []
        for start in range(0, len(boxes), self.chunk):
            chunk = boxes[start : start + self.chunk]
            enc = self.proc(input_boxes=[chunk], original_sizes=[[h, w]], return_tensors="pt")
            out = self.model(
                image_embeddings=emb,
                input_boxes=enc.input_boxes.to(self.device, torch.bfloat16),
                multimask_output=False,
            )
            # pred_masks [1, N, 1, h', w'] low-res logits over the resized square input; the
            # processor resizes without padding, so a direct resize maps it back to the image.
            lo = out.pred_masks[0, :, 0].float()
            m = F.interpolate(lo[:, None], size=(hs, ws), mode="bilinear", align_corners=False)
            m = m[:, 0] > 0
            rows, cols = m.any(2), m.any(1)  # [N, hs], [N, ws]
            ar_h = torch.arange(hs, device=m.device)
            ar_w = torch.arange(ws, device=m.device)
            big = 1 << 30
            y0 = torch.where(rows, ar_h, big).min(1).values
            y1 = torch.where(rows, ar_h, -1).max(1).values + 1
            x0 = torch.where(cols, ar_w, big).min(1).values
            x1 = torch.where(cols, ar_w, -1).max(1).values + 1
            empty = ~rows.any(1)
            bx = torch.stack([x0, y0, x1, y1], 1).float() / s
            bx[:, 0::2] = bx[:, 0::2].clamp(0, w)
            bx[:, 1::2] = bx[:, 1::2].clamp(0, h)
            for b, e in zip(bx.cpu().tolist(), empty.cpu().tolist(), strict=True):
                tboxes.append(None if e else [round(v, 2) for v in b])
            ious += [round(v, 4) for v in out.iou_scores[0, :, 0].float().cpu().tolist()]
            objs += [round(v, 3) for v in out.object_score_logits[0, :, 0].float().cpu().tolist()]
        return tboxes, ious, objs


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--pred", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--split", default="valid")
    p.add_argument("--datasets", required=True)
    p.add_argument("--topk", type=int, default=100)
    p.add_argument("--chunk", type=int, default=64)
    p.add_argument("--max-side", type=int, default=1536)
    p.add_argument("--shard", default="0/1")
    p.add_argument("--limit", type=int, default=0)
    args = p.parse_args()
    ds = args.datasets
    names = Path(ds[1:]).read_text().split() if ds.startswith("@") else ds.split(",")
    si, sn = map(int, args.shard.split("/"))
    tight = Tightener("cuda", args.chunk, args.max_side)
    for dataset in names[si::sn]:
        src = Path(args.pred) / dataset / f"{args.split}.jsonl"
        dest = Path(args.out) / dataset / f"{args.split}.jsonl"
        if not src.exists() or dest.exists():
            continue
        recs = {}
        for line in src.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                recs[r["image_id"]] = r
        out, t0, n_box = [], time.time(), 0
        imgs = images(dataset, args.split)
        if args.limit:
            imgs = imgs[: args.limit]
        for image_id, path in imgs:
            r = recs.get(image_id)
            if not r or not r["boxes"]:
                continue
            order = sorted(range(len(r["scores"])), key=lambda i: -r["scores"][i])[: args.topk]
            tb, iou, obj = tight(load_rgb(path), [r["boxes"][i] for i in order])
            n_box += len(order)
            out.append({"image_id": image_id, "idx": order, "tbox": tb, "iou": iou, "obj": obj})
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(".tmp")
        tmp.write_text("".join(json.dumps(o) + "\n" for o in out))
        tmp.rename(dest)
        dt = time.time() - t0
        print(
            f"tightened {dataset} {args.split}: {len(imgs)} images, {n_box} boxes, {dt:.1f}s "
            f"({dt / max(1, len(imgs)):.3f} s/img)",
            flush=True,
        )


if __name__ == "__main__":
    main()
