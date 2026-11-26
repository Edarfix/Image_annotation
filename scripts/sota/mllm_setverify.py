"""MLLM set-verifier (zero-shot, one call per image): the MLLM sees the image with the top-K boxes
of a detector run (e.g. `five`) drawn as numbered coloured overlays, the class names and the
numbered list (proposed class + pixel box), and answers P(correct class and extent) per box.

Output ``cache/sota/verify/setver_<tag>/<dataset>/<split>.jsonl``: ``{"image_id", "p_yes": [...]}``
aligned with the first K boxes of the input record (score order), None for a box the answer
skipped: the format of ``verify.py``, so ``rescore.py`` combines it with the detector scores.
Raw answers go to ``<split>.cache.jsonl`` as they arrive (resumable; ``--reparse`` re-reads them).
Backends and usage logging: those of ``mllm_detect.py`` (claude_cli, codex_cli, mistral, vllm).

Usage: python3 mllm_setverify.py --backend claude_cli --model claude-sonnet-5-5 --tag sonnet
       --pred cache/sota/fused/five --split test --images research/.../mt2_test.json [--k 30]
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

from mllm_detect import CLI, DATA, ROOT, chat, fmt_names, parse
from PIL import Image, ImageDraw, ImageFont, ImageOps

COLORS = ["#e6194b", "#3cb44b", "#4363d8", "#f58231", "#911eb4",
          "#42d4f4", "#f032e6", "#9a6324", "#800000", "#000075"]  # fmt: skip
PROMPT_FILE = Path(__file__).resolve().parent / "prompts/mllm_setverify_v1.json"


def overlay(path: Path, boxes: list, max_side: int, max_pixels: int) -> tuple[str, int, int, list]:
    """Resized image with numbered boxes; returns base64 JPEG, sent size, boxes in sent pixels."""
    with Image.open(path) as im:
        image = ImageOps.exif_transpose(im).convert("RGB")
    w0, h0 = image.size
    s = min(1.0, max_side / max(w0, h0))
    if max_pixels:
        s = min(s, (max_pixels / (w0 * h0)) ** 0.5)
    if s < 1.0:
        image = image.resize((round(w0 * s), round(h0 * s)))
    sx, sy = image.width / w0, image.height / h0
    sent = [[round(b[0] * sx), round(b[1] * sy), round(b[2] * sx), round(b[3] * sy)] for b in boxes]
    draw = ImageDraw.Draw(image)
    long = max(image.size)
    lw, fs = max(2, round(long / 400)), max(12, round(long / 45))
    font = ImageFont.load_default(size=fs)
    for i, (x0, y0, x1, y1) in enumerate(sent):
        c = COLORS[i % len(COLORS)]
        draw.rectangle([x0, y0, x1, y1], outline=c, width=lw)
        t = str(i + 1)
        tw, th = draw.textbbox((0, 0), t, font=font)[2:]
        ty = y0 - th - 2 if y0 - th - 2 >= 0 else y0 + lw
        draw.rectangle([x0, ty, x0 + tw + 4, ty + th + 2], fill=c)
        draw.text((x0 + 2, ty), t, fill="white", font=font)
    buf = io.BytesIO()
    image.save(buf, format="JPEG", quality=92)
    return base64.b64encode(buf.getvalue()).decode(), image.width, image.height, sent


def read_p(answer: str, k: int) -> list:
    ps: list = [None] * k
    for it in parse(answer):
        try:
            i, p = int(it.get("id")), float(it.get("p", it.get("score")))
        except (TypeError, ValueError):
            continue
        if 1 <= i <= k:
            ps[i - 1] = round(max(0.0, min(1.0, p)), 4)
    return ps


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--backend", required=True, choices=["vllm", "mistral", *CLI])
    p.add_argument("--model", required=True)
    p.add_argument("--tag", required=True)
    p.add_argument("--pred", required=True, type=Path, help="detector predictions to verify")
    p.add_argument("--split", default="valid")
    p.add_argument("--images", type=Path, default=None, help="JSON {dataset: [image_id]}")
    p.add_argument("--datasets", default=None, help="a,b (default: the --images keys)")
    p.add_argument("--k", type=int, default=30)
    p.add_argument("--prompt-file", type=Path, default=PROMPT_FILE)
    p.add_argument("--max-side", type=int, default=1568)
    p.add_argument("--max-pixels", type=int, default=1150000)
    p.add_argument("--effort", default=None)
    p.add_argument("--endpoint", default="https://api.mistral.ai/v1")
    p.add_argument("--max-tokens", type=int, default=8192)
    p.add_argument("--concurrency", type=int, default=4)
    p.add_argument("--who", default="?")
    p.add_argument("--reparse", action="store_true", help="rebuild outputs from the cache only")
    args = p.parse_args()
    args.prompt = json.loads(args.prompt_file.read_text())
    key = None
    if args.backend == "mistral" and not args.reparse:
        from expand_names import mistral_key

        key = mistral_key()
    subset = json.loads(args.images.read_text())
    datasets = args.datasets.split(",") if args.datasets else list(subset)
    out_root = ROOT / "cache/sota/verify" / f"setver_{args.tag}"
    sub_log = ROOT / "research/rf100vl_sota/subscription_usage.jsonl"
    api_log = ROOT / "research/rf100vl_sota/api_usage.jsonl"
    today = time.strftime("%Y-%m-%d")
    cache_key = [args.model, args.prompt_file.name, args.k, args.max_side, args.max_pixels]
    cache_key += [args.effort] if args.effort else []
    lock = threading.Lock()
    failed = []
    for dataset in datasets:
        root = DATA / "rf100vl" / dataset / args.split
        coco = json.loads((root / "_annotations.coco.json").read_text())
        names = [c["name"] for c in sorted(coco["categories"], key=lambda c: c["id"])]
        files = {f"{args.split}/{im['id']}": im["file_name"] for im in coco["images"]}
        preds = {
            r["image_id"]: r
            for r in map(json.loads, (args.pred / dataset / f"{args.split}.jsonl").open())
        }
        dest = out_root / dataset / f"{args.split}.jsonl"
        dest.parent.mkdir(parents=True, exist_ok=True)
        cache_f = dest.with_suffix(".cache.jsonl")
        cache = {}
        if cache_f.exists():
            for line in cache_f.read_text().splitlines():
                c = json.loads(line)
                if c.get("key") == cache_key:
                    cache[c["image_id"]] = c
        tok = [0, 0]

        def one(iid: str, dataset=dataset, names=names, root=root, files=files, preds=preds,
                cache=cache, cache_f=cache_f, tok=tok) -> dict | None:  # fmt: skip
            rec = preds.get(iid, {"boxes": [], "labels": []})
            k = min(args.k, len(rec["boxes"]))
            if k == 0:
                return {"image_id": iid, "p_yes": []}
            if iid in cache:
                return {"image_id": iid, "p_yes": read_p(cache[iid]["raw"], k)}
            if args.reparse:
                return None
            b64, w, h, sent = overlay(
                root / "images" / files[iid], rec["boxes"][:k], args.max_side, args.max_pixels
            )
            lines = "\n".join(f"{i + 1}. {names[rec['labels'][i]]} {sent[i]}" for i in range(k))
            text = args.prompt["user"].format(k=k, names=fmt_names(args.prompt, names), w=w, h=h, lines=lines)
            try:
                answer, finish, usage = chat(args, key, b64, text)
            except RuntimeError as exc:
                print(f"FAILED {dataset} {iid}: {exc}", flush=True)
                return None
            entry = {"image_id": iid, "key": cache_key, "raw": answer, "finish": finish,
                     "k": k, "sent_wh": [w, h], "audit": usage.get("audit"), "date": today,
                     "usage": {a: b for a, b in usage.items() if a != "audit"}}  # fmt: skip
            with lock:
                with cache_f.open("a") as f:
                    f.write(json.dumps(entry) + "\n")
                if args.backend in CLI:
                    with sub_log.open("a") as f:
                        f.write(json.dumps({
                            "date": today, "who": args.who, "task": f"mllm_setverify {args.tag}",
                            "model": (usage.get("audit") or {}).get("model") or args.model,
                            "image": f"{dataset}/{iid}", "input_tokens": usage["input_tokens"],
                            "output_tokens": usage["output_tokens"],
                            "usd_equiv": usage["usd_equiv"]}) + "\n")  # fmt: skip
                else:
                    tok[0] += usage.get("prompt_tokens", 0)
                    tok[1] += usage.get("completion_tokens", 0)
            return {"image_id": iid, "p_yes": read_p(answer, k)}

        with ThreadPoolExecutor(args.concurrency) as pool:
            res = list(pool.map(one, subset.get(dataset, [])))
        if args.backend == "mistral" and tok[0]:
            from mllm_detect import API_PRICES

            pin, pout = API_PRICES.get(args.model, (0.0, 0.0))
            with api_log.open("a") as f:
                f.write(json.dumps({
                    "date": today, "who": args.who, "task": f"mllm_setverify {args.tag}",
                    "model": args.model, "dataset": dataset, "prompt_tokens": tok[0],
                    "completion_tokens": tok[1],
                    "usd": round((tok[0] * pin + tok[1] * pout) / 1e6, 5)}) + "\n")  # fmt: skip
        if any(r is None for r in res):
            failed.append(dataset)
            continue
        prev = {}
        if dest.exists():
            prev = {r["image_id"]: r for r in map(json.loads, dest.read_text().splitlines())}
        prev |= {r["image_id"]: r for r in res}
        dest.write_text("".join(json.dumps(r) + "\n" for r in prev.values()))
        n_none = sum(p is None for r in res for p in r["p_yes"])
        print(f"{args.tag} {dataset}: {len(res)} images, {n_none} boxes without p", flush=True)
    if failed:
        print(f"{len(failed)} dataset(s) incomplete: {failed}", flush=True)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
