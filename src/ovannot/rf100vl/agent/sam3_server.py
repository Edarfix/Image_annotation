"""SAM 3 prompt-evaluation server for the agent + SAM 3 loop (``agent_sam3.py``), run inside the
vLLM container on one GPU (``sam3_prompt_server.sbatch``).

API (JSON):
- ``GET /health`` -> ``{"status": "ok"}``
- ``POST /detect`` with ``{"dataset", "split", "phrases": [str]}`` -> ``{"images": {image_id:
  {phrase: {"boxes": [[x0, y0, x1, y1]], "scores": []}}}}`` for every image of that RF100-VL
  split, absolute-pixel xyxy boxes, scores above 0.01, at most 300 boxes per phrase and image.

Same model and scoring as ``propose.py sam3`` (``Sam3Proposer``: bf16, score =
sigmoid(logit) * sigmoid(presence)). Vision features are cached per image on the GPU and
results per (image, phrase), so re-sending a prompt costs nothing. The server never reads
annotations: labels stay with the CPU-side client.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import os
import socket
import threading
import time
from collections import OrderedDict
from pathlib import Path

import torch
import uvicorn
from fastapi import FastAPI
from PIL import Image, ImageOps
from pydantic import BaseModel

from ovannot.rf100vl import common
from ovannot.rf100vl.propose import Sam3Proposer, _expand, images, load_rgb

ROOT = common.ROOT
MAX_PER_PHRASE = 300


class DetectRequest(BaseModel):
    dataset: str
    split: str
    phrases: list[str]


class ImageRequest(BaseModel):
    image_b64: str
    phrases: list[str]


def build_app(threshold: float, batch: int, device: str = "cuda") -> FastAPI:
    prop = Sam3Proposer(device, threshold, batch)
    lock = threading.Lock()  # one GPU, one request at a time
    vis_cache: dict[str, tuple[object, int, int]] = {}  # image path -> (features, w, h)
    res_cache: dict[tuple[str, str], tuple[list, list]] = {}  # (image path, phrase) -> result
    app = FastAPI()
    img_cache: OrderedDict[str, tuple[object, int, int]] = OrderedDict()  # sha1 -> features (LRU)

    @torch.inference_mode()
    def run_image(path: Path, phrases: list[str]) -> None:
        key = str(path)
        todo = [ph for ph in phrases if (key, ph) not in res_cache]
        if not todo:
            return
        if key not in vis_cache:
            image = load_rgb(path)
            inputs = prop.proc(images=image, return_tensors="pt").to(device)
            vis = prop.model.get_vision_features(
                pixel_values=inputs.pixel_values.to(torch.bfloat16)
            )
            vis_cache[key] = (vis, *image.size)
        vis, w, h = vis_cache[key]
        for start in range(0, len(todo), prop.batch):
            chunk = todo[start : start + prop.batch]
            text = prop.proc(text=chunk, return_tensors="pt", padding=True).to(device)
            out = prop.model(vision_embeds=_expand(vis, len(chunk)), **text)
            sc = out.pred_logits.float().sigmoid()
            if out.presence_logits is not None:
                sc = sc * out.presence_logits.float().sigmoid()
            bx = out.pred_boxes.float() * torch.tensor([w, h, w, h], device=sc.device)
            for j, ph in enumerate(chunk):
                s, order = sc[j].sort(descending=True)
                keep = order[s > threshold][:MAX_PER_PHRASE]
                res_cache[(key, ph)] = (
                    [[round(v, 2) for v in b] for b in bx[j][keep].cpu().tolist()],
                    [round(v, 5) for v in sc[j][keep].cpu().tolist()],
                )

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "cached_images": len(vis_cache), "cached_results": len(res_cache)}

    @app.post("/detect")
    def detect(req: DetectRequest) -> dict:
        phrases = list(dict.fromkeys(p.strip() for p in req.phrases if p.strip()))
        t0 = time.time()
        out = {}
        with lock:
            for image_id, path in images(req.dataset, req.split):
                run_image(path, phrases)
                out[image_id] = {
                    ph: dict(zip(("boxes", "scores"), res_cache[(str(path), ph)], strict=False))
                    for ph in phrases
                }
        print(
            f"detect {req.dataset}/{req.split}: {len(out)} images x {len(phrases)} phrases "
            f"in {time.time() - t0:.1f}s",
            flush=True,
        )
        return {"images": out}

    @torch.inference_mode()
    def run_bytes(data: bytes, phrases: list[str]) -> tuple[dict, int, int]:
        key = hashlib.sha1(data).hexdigest()
        if key in img_cache:
            img_cache.move_to_end(key)
        else:
            with Image.open(io.BytesIO(data)) as im:
                image = ImageOps.exif_transpose(im).convert("RGB")
            inputs = prop.proc(images=image, return_tensors="pt").to(device)
            vis = prop.model.get_vision_features(
                pixel_values=inputs.pixel_values.to(torch.bfloat16)
            )
            img_cache[key] = (vis, *image.size)
            while len(img_cache) > 256:
                img_cache.popitem(last=False)
        vis, w, h = img_cache[key]
        out_d = {}
        todo = [ph for ph in phrases if (key, ph) not in res_cache]
        for start in range(0, len(todo), prop.batch):
            chunk = todo[start : start + prop.batch]
            text = prop.proc(text=chunk, return_tensors="pt", padding=True).to(device)
            out = prop.model(vision_embeds=_expand(vis, len(chunk)), **text)
            sc = out.pred_logits.float().sigmoid()
            if out.presence_logits is not None:
                sc = sc * out.presence_logits.float().sigmoid()
            bx = out.pred_boxes.float() * torch.tensor([w, h, w, h], device=sc.device)
            for j, ph in enumerate(chunk):
                s, order = sc[j].sort(descending=True)
                keep = order[s > threshold][:MAX_PER_PHRASE]
                res_cache[(key, ph)] = (
                    [[round(v, 2) for v in b] for b in bx[j][keep].cpu().tolist()],
                    [round(v, 5) for v in sc[j][keep].cpu().tolist()],
                )
        for ph in phrases:
            out_d[ph] = dict(zip(("boxes", "scores"), res_cache[(key, ph)], strict=False))
        return out_d, w, h

    @app.post("/detect_image")
    def detect_image(req: ImageRequest) -> dict:
        phrases = list(dict.fromkeys(p.strip() for p in req.phrases if p.strip()))
        data = base64.b64decode(req.image_b64)
        with lock:
            res, w, h = run_bytes(data, phrases)
        return {"results": res, "width": w, "height": h}

    return app


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--threshold", type=float, default=0.01)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--device", default="cuda", help="cuda, or cpu (CPU-only job, same bf16 model)")
    p.add_argument("--address-file", default=str(ROOT / "cache/rf100vl/agent/server.txt"))
    args = p.parse_args()
    app = build_app(args.threshold, args.batch, args.device)
    addr = Path(args.address_file)
    addr.parent.mkdir(parents=True, exist_ok=True)
    ip = socket.gethostbyname(socket.gethostname())
    addr.write_text(f"{ip}:{args.port} {os.environ.get('SLURM_JOB_ID', '')}\n")
    uvicorn.run(app, host="0.0.0.0", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
