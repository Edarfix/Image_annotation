"""Tiling for crowded images (workstream B, round 2): extra MLLM calls on 2x2 overlapping tiles of
the images judged crowded, merged with the full-image answer of a base run.

Crowdedness is decided without labels, from the base MLLM run's own answer (``--min-boxes N``: the
full-image answer has >= N boxes, or was truncated) or from a detector run (``--crowd-pred DIR
--crowd-tau T --min-boxes N``: >= N boxes with score >= T, e.g. `five`).

Each tile (2x2, ``--overlap`` fraction of the tile size shared with its neighbour) is cropped from
the original image, resized so that its long side is ``--tile-side`` (up-scaling allowed: the model
sees small objects larger), and sent with the same prompt / coords / model as the base run. Tile
boxes are mapped back to original pixels; with ``--drop-edge`` a tile box touching an inner tile
edge is dropped (the object is cut; the neighbour tile or the full image covers it). Merge, per
class: the full-image boxes and the tile boxes are clustered greedily (IoU >= ``--merge-iou``,
highest score first); a cluster keeps the score-weighted mean box and the max score.

Raw tile answers are cached in ``mllm_<tag>/<dataset>/<split>.tiles.cache.jsonl`` (key: model,
prompt, coords, tile side, overlap; per image and tile), so the merge settings can be re-tuned
offline with ``--offline`` (no call; an image without cached tiles keeps its full-image boxes).

Usage: python3 mllm_tiles.py --base B2_ml4_v2_dev --tag B2_ml4_v2_tiles_dev --backend mistral
       --model mistral-large-4 --coords rel1000_explicit --prompt-file prompts/mllm_detect_v2.json
       --split valid [--images LIST.json] [--min-boxes 8] [--drop-edge] [--merge-iou 0.55]
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from mllm_detect import API_PRICES, CLI, DATA, OUT, ROOT, chat, fmt_names, parse, to_boxes
from PIL import Image, ImageOps


def tiles_of(w: int, h: int, overlap: float) -> list[tuple[int, int, int, int]]:
    """2x2 tiles (x0, y0, x1, y1) in original pixels, each sharing `overlap` of its size."""
    tw, th = w / (2 - overlap), h / (2 - overlap)
    xs, ys = [(0, tw), (w - tw, w)], [(0, th), (h - th, h)]
    return [(round(a), round(c), round(b), round(d)) for (c, d) in ys for (a, b) in xs]


def encode_tile(image: Image.Image, box: tuple, side: int) -> tuple[str, int, int]:
    crop = image.crop(box)
    s = side / max(crop.size)
    crop = crop.resize((max(1, round(crop.width * s)), max(1, round(crop.height * s))))
    buf = io.BytesIO()
    crop.save(buf, format="JPEG", quality=92)
    return base64.b64encode(buf.getvalue()).decode(), crop.width, crop.height


def iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    x0, y0 = np.maximum(a[0], b[:, 0]), np.maximum(a[1], b[:, 1])
    x1, y1 = np.minimum(a[2], b[:, 2]), np.minimum(a[3], b[:, 3])
    inter = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]) - inter
    return inter / np.maximum(ua, 1e-9)


def merge(boxes: list, scores: list, labels: list, thr: float) -> tuple[list, list, list]:
    """Greedy per-class clustering: score-weighted mean box, max score."""
    ob, os_, ol = [], [], []
    for c in sorted(set(labels)):
        idx = [i for i, lab in enumerate(labels) if lab == c]
        idx.sort(key=lambda i: -scores[i])
        b = np.array([boxes[i] for i in idx], float)
        s = np.array([scores[i] for i in idx], float)
        used = np.zeros(len(idx), bool)
        for j in range(len(idx)):
            if used[j]:
                continue
            m = (~used) & (iou(b[j], b) >= thr)
            used |= m
            w = np.maximum(s[m], 1e-6)
            ob.append([round(float(v), 2) for v in (b[m] * w[:, None]).sum(0) / w.sum()])
            os_.append(float(s[m].max()))
            ol.append(c)
    order = sorted(range(len(ob)), key=lambda i: -os_[i])
    return [ob[i] for i in order], [os_[i] for i in order], [ol[i] for i in order]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--base", required=True, help="tag of the full-image MLLM run")
    p.add_argument("--tag", required=True)
    p.add_argument("--backend", required=True, choices=["vllm", "mistral", *CLI])
    p.add_argument("--model", required=True)
    p.add_argument("--endpoint", default="https://api.mistral.ai/v1")
    p.add_argument("--coords", default="rel1000_explicit")
    p.add_argument("--prompt-file", type=Path, required=True)
    p.add_argument("--split", default="valid")
    p.add_argument("--images", type=Path, default=None)
    p.add_argument("--datasets", default=None)
    p.add_argument("--min-boxes", type=int, default=8)
    p.add_argument("--crowd-pred", type=Path, default=None, help="detector run for crowdedness")
    p.add_argument("--crowd-tau", type=float, default=0.3)
    p.add_argument("--overlap", type=float, default=0.2)
    p.add_argument("--tile-side", type=int, default=1280)
    p.add_argument("--drop-edge", action="store_true")
    p.add_argument("--merge-iou", type=float, default=0.55)
    p.add_argument("--tile-score", type=float, default=1.0, help="multiplier of tile scores")
    p.add_argument("--lenient", action="store_true")
    p.add_argument("--effort", default=None)
    p.add_argument("--max-tokens", type=int, default=8192)
    p.add_argument("--concurrency", type=int, default=4)
    p.add_argument("--offline", action="store_true", help="cached tiles only, no call")
    p.add_argument("--cache-from", default=None, help="tag whose tile cache is read and extended")
    p.add_argument("--who", default="?")
    args = p.parse_args()
    args.prompt = json.loads(args.prompt_file.read_text())
    key = None
    if args.backend == "mistral" and not args.offline:
        from expand_names import mistral_key

        key = mistral_key()
    subset = json.loads(args.images.read_text()) if args.images else None
    base = OUT / f"mllm_{args.base}"
    datasets = (
        args.datasets.split(",")
        if args.datasets
        else (list(subset) if subset else sorted(d.name for d in base.iterdir() if d.is_dir()))
    )
    cache_key = [args.model, args.prompt_file.name, args.coords, args.tile_side, args.overlap]
    cache_key += [args.effort] if args.effort else []
    api_log = ROOT / "research/rf100vl_sota/api_usage.jsonl"
    sub_log = ROOT / "research/rf100vl_sota/subscription_usage.jsonl"
    today = time.strftime("%Y-%m-%d")
    lock = threading.Lock()
    n_crowded = n_images = 0
    for dataset in datasets:
        root = DATA / "rf100vl" / dataset / args.split
        coco = json.loads((root / "_annotations.coco.json").read_text())
        names = [c["name"] for c in sorted(coco["categories"], key=lambda c: c["id"])]
        files = {f"{args.split}/{im['id']}": im["file_name"] for im in coco["images"]}
        bf = base / dataset / f"{args.split}.jsonl"
        if not bf.exists():
            print(f"skip {dataset}: no base run", flush=True)
            continue
        recs = {r["image_id"]: r for r in map(json.loads, bf.open())}
        finish = {}
        cf = bf.with_suffix(".cache.jsonl")
        if cf.exists():
            finish = {c["image_id"]: c.get("finish", "") for c in map(json.loads, cf.open())}
        crowd_n = None
        if args.crowd_pred:
            crowd_n = {
                r["image_id"]: sum(s >= args.crowd_tau for s in r["scores"])
                for r in map(json.loads, (args.crowd_pred / dataset / f"{args.split}.jsonl").open())
            }
        ids = [i for i in recs if subset is None or i in set(subset.get(dataset, []))]
        dest = OUT / f"mllm_{args.tag}" / dataset / f"{args.split}.jsonl"
        dest.parent.mkdir(parents=True, exist_ok=True)
        tcache_f = OUT / f"mllm_{args.cache_from or args.tag}" / dataset / f"{args.split}.tiles.cache.jsonl"
        tcache_f.parent.mkdir(parents=True, exist_ok=True)
        tcache = {}
        if tcache_f.exists():
            for c in map(json.loads, tcache_f.open()):
                if c.get("key") == cache_key:
                    tcache[(c["image_id"], c["tile"])] = c
        tok = [0, 0]

        def crowded(iid: str, recs=recs, finish=finish, crowd_n=crowd_n) -> bool:
            if crowd_n is not None:
                return crowd_n.get(iid, 0) >= args.min_boxes
            return len(recs[iid]["boxes"]) >= args.min_boxes or finish.get(iid) == "length"

        def one(iid: str, names=names, root=root, files=files, recs=recs, tcache=tcache,
                tcache_f=tcache_f, tok=tok) -> dict:  # fmt: skip
            rec = recs[iid]
            if not crowded(iid):
                return rec
            with Image.open(root / "images" / files[iid]) as im:
                image = ImageOps.exif_transpose(im).convert("RGB")
            w0, h0 = image.size
            tiles = tiles_of(w0, h0, args.overlap)
            bx, sc, lb = list(rec["boxes"]), list(rec["scores"]), list(rec["labels"])
            for t, tb in enumerate(tiles):
                c = tcache.get((iid, t))
                if c is None:
                    if args.offline:
                        continue
                    b64, ws, hs = encode_tile(image, tb, args.tile_side)
                    text = args.prompt["user"].format(
                        names=fmt_names(args.prompt, names),
                        coords=args.prompt["coords"].get(args.coords, "").format(w=ws, h=hs),
                    )
                    try:
                        answer, fin, usage = chat(args, key, b64, text)
                    except RuntimeError as exc:
                        print(f"FAILED {iid} tile {t}: {exc}", flush=True)
                        continue
                    c = {"image_id": iid, "tile": t, "key": cache_key, "raw": answer,
                         "finish": fin, "tile_box": list(tb), "sent_wh": [ws, hs],
                         "usage": {a: b for a, b in usage.items() if a != "audit"},
                         "date": today}  # fmt: skip
                    with lock:
                        with tcache_f.open("a") as f:
                            f.write(json.dumps(c) + "\n")
                        if args.backend in CLI:
                            with sub_log.open("a") as f:
                                f.write(json.dumps({
                                    "date": today, "who": args.who,
                                    "task": f"mllm_tiles {args.tag}", "model": args.model,
                                    "image": f"{iid}#{t}", "input_tokens": usage["input_tokens"],
                                    "output_tokens": usage["output_tokens"],
                                    "usd_equiv": usage["usd_equiv"]}) + "\n")  # fmt: skip
                        else:
                            tok[0] += usage.get("prompt_tokens", 0)
                            tok[1] += usage.get("completion_tokens", 0)
                x0, y0, x1, y1 = c["tile_box"]
                tw, th = x1 - x0, y1 - y0
                b, s, lab = to_boxes(
                    parse(c["raw"]), names, args.coords, c["sent_wh"], (tw, th), args.lenient
                )
                for bb, ss, ll in zip(b, s, lab, strict=True):
                    if args.drop_edge:
                        ex, ey = 0.01 * tw, 0.01 * th
                        cut = (
                            (x0 > 0 and bb[0] <= ex) or (x1 < w0 and bb[2] >= tw - ex)
                            or (y0 > 0 and bb[1] <= ey) or (y1 < h0 and bb[3] >= th - ey)
                        )  # fmt: skip
                        if cut:
                            continue
                    bx.append([bb[0] + x0, bb[1] + y0, bb[2] + x0, bb[3] + y0])
                    sc.append(ss * args.tile_score)
                    lb.append(ll)
            if not bx:
                return rec
            mb, ms, ml = merge(bx, sc, lb, args.merge_iou)
            return {"image_id": iid, "boxes": mb, "scores": ms, "labels": ml, "tiled": 1}

        with ThreadPoolExecutor(args.concurrency) as pool:
            out = list(pool.map(one, ids))
        prev = {}
        if dest.exists():
            prev = {r["image_id"]: r for r in map(json.loads, dest.open())}
        prev |= {r["image_id"]: r for r in out}
        dest.write_text("".join(json.dumps(r) + "\n" for r in prev.values()))
        nc = sum(r.get("tiled", 0) for r in out)
        n_crowded += nc
        n_images += len(out)
        if args.backend == "mistral" and tok[0]:
            pin, pout = API_PRICES.get(args.model, (0.0, 0.0))
            with api_log.open("a") as f:
                f.write(json.dumps({
                    "date": today, "who": args.who, "task": f"mllm_tiles {args.tag}",
                    "model": args.model, "dataset": dataset, "prompt_tokens": tok[0],
                    "completion_tokens": tok[1],
                    "usd": round((tok[0] * pin + tok[1] * pout) / 1e6, 5)}) + "\n")  # fmt: skip
        print(f"{args.tag} {dataset}: {len(out)} images, {nc} tiled", flush=True)
    print(f"total {n_images} images, {n_crowded} tiled", flush=True)


if __name__ == "__main__":
    main()
