"""Cache raw detector proposals for RF100-VL splits (run inside the vLLM container, on a GPU).

One file per (model, dataset, split): ``<out>/<tag>/<dataset>/<split>.jsonl``. Each line is
``{"image_id": "<split>/<coco id>", "boxes": [[x0, y0, x1, y1]], "scores": [], "labels": []}``:
absolute-pixel xyxy boxes, labels are class indices in the dataset's category order. Scores
are kept down to a low threshold so that fusion and re-scoring can run later on CPU.

Models (the setting is zero-shot: class names only):
- ``sam3``: ``Sam3Model``, one text prompt per class, vision features computed once per image
  and expanded over a batch of prompts.
- ``mmgdino``: ``MMGroundingDinoForObjectDetection``, all class names in one caption
  ("a. b. c."), split in chunks under the 256-token limit; class score = mean of the sigmoid
  logits over the class's tokens (mmdet's ``convert_grounding_to_cls_scores``).
- ``yoloe_*``: YOLOE (Ultralytics ``YOLOE``, text prompts): one MobileCLIP text embedding per class
  name (``set_classes``), end-to-end head, boxes down to ``--threshold`` (default 0.001 for YOLOE,
  the Ultralytics evaluation threshold). Runs in the venv Image_annotation__arm-container-yoloe
  (``scripts/setup/yoloe_env.sh``); checkpoints in ``configs/models/yoloe_*.yaml``.

Usage: python propose.py --model sam3 --datasets a,b --splits valid,test --out DIR
       [--shard i/n] (datasets are split round-robin between shards, one per GPU).
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import torch
from PIL import Image

from ovannot.rf100vl import common
from ovannot.rf100vl.common import categories, images, load_rgb  # re-exported for the workers

DATA = common.DATA
HF = Path(os.environ.get("HF_HUB_CACHE", common.WORKING_DIR / ".cache/huggingface"))
SAM3_SNAP = HF / "models--facebook--sam3/snapshots/3c879f39826c281e95690f02c7821c4de09afae7"
SHARED_HUB = Path("/lustre/work/pdl16831/shared/models/huggingface/hub")


def _snap(hub: Path, repo: str) -> str:
    snaps = sorted((hub / f"models--{repo.replace('/', '--')}" / "snapshots").glob("*"))
    return str(snaps[0]) if snaps else repo


# Grounding-DINO-family checkpoints (all MMGroundingDinoForObjectDetection or
# GroundingDinoForObjectDetection in transformers 5.13).
MMGDINO = {
    "mmgdino_l": _snap(HF, "openmmlab-community/mm_grounding_dino_large_all"),
    "mmgdino_l_o365": _snap(HF, "openmmlab-community/mm_grounding_dino_large_o365v2_oiv6_goldg"),
    "mmgdino_b": "/lustre/work/pdl16831/shared/models/hf_local/mmgdino_base",
    "gdino_t": _snap(SHARED_HUB, "IDEA-Research/grounding-dino-tiny"),
    "gdino_b": _snap(SHARED_HUB, "IDEA-Research/grounding-dino-base"),
}


# YOLOE checkpoints (Ultralytics release assets v8.4.0, sha256 in configs/models/yoloe_*.yaml),
# downloaded on the login node to $WORKING_DIR/.cache/ultralytics.
ULTRA = common.WORKING_DIR / ".cache/ultralytics"
YOLOE = {
    "yoloe_26x": "yoloe-26x-seg.pt",
    "yoloe_26l": "yoloe-26l-seg.pt",
    "yoloe_11l": "yoloe-11l-seg.pt",
    "yoloe_v8l": "yoloe-v8l-seg.pt",
}


def _expand(obj, n: int):
    """Repeat every tensor of a (nested) model output along the batch dimension."""
    if torch.is_tensor(obj):
        return obj.expand(n, *obj.shape[1:]) if obj.shape[0] == 1 else obj
    if isinstance(obj, (list, tuple)):
        return type(obj)(_expand(o, n) for o in obj)
    if hasattr(obj, "keys"):  # ModelOutput
        out = obj.__class__(**{k: _expand(obj[k], n) for k in obj})
        return out
    return obj


class Sam3Proposer:
    def __init__(self, device: str, threshold: float, batch: int) -> None:
        from transformers import Sam3Model, Sam3Processor

        self.model = Sam3Model.from_pretrained(SAM3_SNAP, torch_dtype=torch.bfloat16).to(device)
        self.model.eval()
        self.proc = Sam3Processor.from_pretrained(SAM3_SNAP)
        self.device, self.threshold, self.batch = device, threshold, batch
        self._text: dict[tuple[str, ...], dict] = {}

    @torch.inference_mode()
    def __call__(self, image: Image.Image, names: list[str]) -> tuple[list, list, list]:
        w, h = image.size
        inputs = self.proc(images=image, return_tensors="pt").to(self.device)
        vis = self.model.get_vision_features(pixel_values=inputs.pixel_values.to(torch.bfloat16))
        boxes, scores, labels = [], [], []
        for start in range(0, len(names), self.batch):
            chunk = tuple(names[start : start + self.batch])
            if chunk not in self._text:
                self._text[chunk] = self.proc(
                    text=list(chunk), return_tensors="pt", padding=True
                ).to(self.device)
            text = self._text[chunk]
            out = self.model(vision_embeds=_expand(vis, len(chunk)), **text)
            # Box-only version of Sam3ImageProcessor.post_process_instance_segmentation
            # (transformers 5.13): score = sigmoid(logit) * sigmoid(presence); pred_boxes are
            # normalised xyxy. Masks are never upsampled (that OOMs on large images).
            sc = out.pred_logits.float().sigmoid()
            if out.presence_logits is not None:
                sc = sc * out.presence_logits.float().sigmoid()
            bx = out.pred_boxes.float() * torch.tensor([w, h, w, h], device=sc.device)
            for j in range(len(chunk)):
                keep = sc[j] > self.threshold
                b = bx[j][keep].cpu().tolist()
                boxes += b
                scores += sc[j][keep].cpu().tolist()
                labels += [start + j] * len(b)
        return boxes, scores, labels


class MMGDinoProposer:
    def __init__(self, path: str, device: str, threshold: float, topk: int) -> None:
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(path).to(device).eval()
        self.proc = AutoProcessor.from_pretrained(path)
        self.device, self.threshold, self.topk = device, threshold, topk
        self._chunks: dict[tuple[str, ...], list] = {}

    def _prepare(self, names: list[str]) -> list:
        """Chunks of (caption, first class index, token positive map [C, T])."""
        key = tuple(names)
        if key in self._chunks:
            return self._chunks[key]
        tok = self.proc.tokenizer
        chunks, i = [], 0
        while i < len(names):
            caption, spans, j = "", [], i
            while j < len(names):
                piece = names[j].strip().lower()
                cand = caption + piece + ". "
                if j > i and len(tok(cand.strip())["input_ids"]) > 250:
                    break
                spans.append((len(caption), len(caption) + len(piece)))
                caption, j = cand, j + 1
            caption = caption.strip()
            enc = tok(caption, return_offsets_mapping=True)
            pmap = torch.zeros(len(spans), len(enc["input_ids"]))
            for c, (s, e) in enumerate(spans):
                for t, (a, b) in enumerate(enc["offset_mapping"]):
                    if b > a and a >= s and b <= e:
                        pmap[c, t] = 1.0
            chunks.append((caption, i, pmap))
            i = j
        self._chunks[key] = chunks
        return chunks

    @torch.inference_mode()
    def __call__(self, image: Image.Image, names: list[str]) -> tuple[list, list, list]:
        w, h = image.size
        boxes, scores, labels = [], [], []
        for caption, first, pmap in self._prepare(names):
            inputs = self.proc(images=image, text=caption, return_tensors="pt").to(self.device)
            out = self.model(**inputs)
            logits = out.logits[0].float().sigmoid()  # [Q, 256]
            pm = pmap.to(self.device)
            pm = pm / pm.sum(-1, keepdim=True).clamp(min=1)
            cls = logits[:, : pm.shape[1]] @ pm.T  # [Q, C]
            flat = cls.flatten()
            k = min(self.topk, flat.numel())
            val, idx = flat.topk(k)
            keep = val >= self.threshold
            val, idx = val[keep], idx[keep]
            q, c = idx // cls.shape[1], idx % cls.shape[1]
            cxcywh = out.pred_boxes[0, q].float()
            xyxy = torch.stack(
                [
                    (cxcywh[:, 0] - cxcywh[:, 2] / 2) * w,
                    (cxcywh[:, 1] - cxcywh[:, 3] / 2) * h,
                    (cxcywh[:, 0] + cxcywh[:, 2] / 2) * w,
                    (cxcywh[:, 1] + cxcywh[:, 3] / 2) * h,
                ],
                -1,
            )
            boxes += xyxy.cpu().tolist()
            scores += val.cpu().tolist()
            labels += (c + first).cpu().tolist()
        return boxes, scores, labels


class YoloeProposer:
    """YOLOE with text prompts: the class names of the dataset are the vocabulary."""

    def __init__(self, weights: str, device: str, threshold: float, imgsz: int, max_det: int):
        # Offline, no telemetry, no auto-install, settings and weights under $WORKING_DIR/.cache.
        os.environ.setdefault("YOLO_CONFIG_DIR", str(ULTRA / "config"))
        os.environ.update(YOLO_OFFLINE="1", YOLO_AUTOINSTALL="0", YOLO_VERBOSE="0")
        from ultralytics import YOLOE as _YOLOE
        from ultralytics.utils import SETTINGS

        SETTINGS.update({"sync": False, "weights_dir": str(ULTRA)})
        self.model = _YOLOE(str(ULTRA / weights))
        self.device, self.threshold, self.imgsz, self.max_det = device, threshold, imgsz, max_det
        self._names: list[str] | None = None

    @torch.inference_mode()
    def __call__(self, image: Image.Image, names: list[str]) -> tuple[list, list, list]:
        if names != self._names:
            self.model.set_classes(list(names))
            self._names = list(names)
        r = self.model.predict(
            image,
            conf=self.threshold,
            imgsz=self.imgsz,
            max_det=self.max_det,
            device=self.device,
            verbose=False,
        )[0]
        b = r.boxes
        xyxy, conf, cls = b.xyxy.float().cpu(), b.conf.float().cpu(), b.cls.int().cpu()
        return xyxy.tolist(), conf.tolist(), cls.tolist()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, choices=["sam3", *MMGDINO, *YOLOE])
    p.add_argument("--datasets", required=True, help="comma list, or @file with one per line")
    p.add_argument("--splits", default="valid,test")
    p.add_argument("--out", required=True)
    p.add_argument("--shard", default="0/1")
    p.add_argument("--threshold", type=float, default=None, help="0.01 (0.001 for YOLOE)")
    p.add_argument("--imgsz", type=int, default=640, help="yoloe: inference image size")
    p.add_argument("--device", default="cuda", help="cuda, or cpu (yoloe only)")
    p.add_argument("--batch", type=int, default=16, help="sam3: prompts per forward")
    p.add_argument("--topk", type=int, default=300, help="mmgdino: boxes per caption chunk")
    p.add_argument("--max-per-image", type=int, default=500)
    p.add_argument("--limit", type=int, default=0, help="images per split (0 = all)")
    p.add_argument(
        "--names-file",
        default=None,
        help="JSON {dataset: [[name, alt phrase, ...] per class]} (expand_names.py); "
        "every phrase is prompted and its boxes keep the class of its row",
    )
    p.add_argument("--tag", default="", help="suffix of the output folder name")
    args = p.parse_args()

    ds = args.datasets
    names_all = Path(ds[1:]).read_text().split() if ds.startswith("@") else ds.split(",")
    si, sn = map(int, args.shard.split("/"))
    mine = names_all[si::sn]
    device = args.device
    sync = torch.cuda.synchronize if device.startswith("cuda") else (lambda: None)
    if args.threshold is None:
        args.threshold = 0.001 if args.model in YOLOE else 0.01
    if args.model == "sam3":
        model = Sam3Proposer(device, args.threshold, args.batch)
    elif args.model in YOLOE:
        model = YoloeProposer(
            YOLOE[args.model], device, args.threshold, args.imgsz, args.max_per_image
        )
    else:
        model = MMGDinoProposer(MMGDINO[args.model], device, args.threshold, args.topk)

    expansions = json.loads(Path(args.names_file).read_text()) if args.names_file else {}
    out_name = args.model + (f"_{args.tag}" if args.tag else "")
    for dataset in mine:
        names = categories(dataset)
        phrase_cls = list(range(len(names)))
        if args.names_file:
            rows = expansions[dataset]
            assert [r[0] for r in rows] == names, dataset
            phrase_cls = [c for c, r in enumerate(rows) for _ in r]
            names = [ph for r in rows for ph in r]
        for split in args.splits.split(","):
            if not (DATA / "rf100vl" / dataset / split / "_annotations.coco.json").exists():
                continue
            dest = Path(args.out) / out_name / dataset / f"{split}.jsonl"
            if dest.exists():
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            recs = images(dataset, split)
            if args.limit:
                recs = recs[: args.limit]
            t0, lines, t_model = time.time(), [], 0.0
            for image_id, path in recs:
                img = load_rgb(path)
                sync()
                tm = time.perf_counter()
                b, s, lab = model(img, names)
                sync()
                t_model += time.perf_counter() - tm
                lab = [phrase_cls[x] for x in lab]
                order = sorted(range(len(s)), key=lambda i: -s[i])[: args.max_per_image]
                lines.append(
                    json.dumps(
                        {
                            "image_id": image_id,
                            "boxes": [[round(v, 2) for v in b[i]] for i in order],
                            "scores": [round(s[i], 5) for i in order],
                            "labels": [lab[i] for i in order],
                        }
                    )
                )
            tmp = dest.with_suffix(".tmp")
            tmp.write_text("\n".join(lines) + "\n")
            tmp.rename(dest)
            dt = time.time() - t0
            print(
                f"{args.model} {dataset} {split}: {len(recs)} images, {len(names)} classes, "
                f"{dt:.0f}s ({dt / max(len(recs), 1):.2f}s/img; model call "
                f"{t_model / max(len(recs), 1):.4f}s/img)",
                flush=True,
            )


if __name__ == "__main__":
    main()
