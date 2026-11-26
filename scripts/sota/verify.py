"""MLLM verification of cached proposals: P(yes) that each box shows its class.

For the top-K boxes of every image (from a ``propose.py`` / ``fuse.py`` jsonl), the MLLM sees
a crop around the box with the box drawn in red, and the question "Is the object in the red
box a <class>?". P(yes) = p("yes") / (p("yes") + p("no")) from the first-token logprobs.
Talks to an OpenAI-compatible vLLM server; run inside the container in the same job.

Output ``<out>/<dataset>/<split>.jsonl``: ``{"image_id", "p_yes": [...]}`` aligned with the
first ``len(p_yes)`` boxes of the input record (input order, which is score order).

Usage: python3 verify.py --pred DIR --out DIR --split valid --datasets @list --model NAME
       [--topk 30] [--endpoint http://127.0.0.1:8000/v1] [--concurrency 96]
       [--exemplars N]   (few-shot setting only: N train-box crops per class in the prompt)
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import io
import json
import math
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from openai import AsyncOpenAI
from PIL import Image, ImageDraw, ImageOps

DATA = Path(os.environ.get("OVANNOT_DATA", Path(__file__).resolve().parents[2] / "data"))

QUESTION = (
    "The red rectangle marks one region of an image. Is the object inside the red rectangle "
    'a "{name}"? Answer with yes or no.'
)
EXEMPLAR_INTRO = 'Examples of "{name}", each marked by a red rectangle:'
EXEMPLAR_QUESTION = (
    "Now a new image. Is the object inside the red rectangle {what}? Answer with yes or no."
)
QUESTION_DESC = (
    "The red rectangle marks one region of an image. Is the object inside the red rectangle "
    'a "{name}" ({desc})? Answer with yes or no.'
)


def crop_with_box(image: Image.Image, box: list[float], context: float, min_side: int) -> str:
    w, h = image.size
    x0, y0, x1, y1 = box
    bw, bh = max(x1 - x0, 1), max(y1 - y0, 1)
    pad_x, pad_y = context * bw + 16, context * bh + 16
    cx0, cy0 = max(0, int(x0 - pad_x)), max(0, int(y0 - pad_y))
    cx1, cy1 = min(w, int(x1 + pad_x) + 1), min(h, int(y1 + pad_y) + 1)
    crop = image.crop((cx0, cy0, cx1, cy1))
    scale = max(1.0, min_side / max(1, min(crop.size)))
    scale = min(scale, 1024 / max(crop.size))  # never upscale past 1024 px
    if scale != 1.0:
        crop = crop.resize((max(1, round(crop.width * scale)), max(1, round(crop.height * scale))))
    d = ImageDraw.Draw(crop)
    lw = max(2, round(min(crop.size) / 100))
    d.rectangle(
        [(x0 - cx0) * scale, (y0 - cy0) * scale, (x1 - cx0) * scale, (y1 - cy0) * scale],
        outline=(255, 0, 0),
        width=lw,
    )
    buf = io.BytesIO()
    crop.convert("RGB").save(buf, format="JPEG", quality=90)
    return base64.b64encode(buf.getvalue()).decode()


def p_yes(top: list) -> float:
    py = pn = 0.0
    for t in top:
        tok = t.token.strip().lower()
        if tok == "yes":
            py += math.exp(t.logprob)
        elif tok == "no":
            pn += math.exp(t.logprob)
    return py / (py + pn) if py + pn > 0 else 0.5


def image_part(b64: str) -> dict:
    return {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}}


def exemplar_crops(dataset: str, n: int, context: float, min_side: int) -> list[list[str]]:
    """Few-shot only: per class, crops of the n largest ``train`` boxes, from distinct images."""
    root = DATA / "rf100vl" / dataset / "train"
    coco = json.loads((root / "_annotations.coco.json").read_text())
    cats = [c["id"] for c in sorted(coco["categories"], key=lambda c: c["id"])]
    files = {im["id"]: im["file_name"] for im in coco["images"]}
    by_cat: dict[int, list] = {c: [] for c in cats}
    for a in sorted(coco["annotations"], key=lambda a: -a["bbox"][2] * a["bbox"][3]):
        picked = by_cat.get(a["category_id"])
        if (
            picked is not None
            and len(picked) < n
            and all(a["image_id"] != b["image_id"] for b in picked)
        ):
            picked.append(a)
    out = []
    for c in cats:
        crops = []
        for a in by_cat[c]:
            with Image.open(root / "images" / files[a["image_id"]]) as im:
                image = ImageOps.exif_transpose(im).convert("RGB")
            x, y, w, h = a["bbox"]
            crops.append(crop_with_box(image, [x, y, x + w, y + h], context, min_side))
        out.append(crops)
    return out


async def ask(
    client: AsyncOpenAI,
    model: str,
    b64: str,
    text: str,
    sem: asyncio.Semaphore,
    prefix: list | None = None,
) -> float | None:
    async with sem:
        for attempt in range(3):
            try:
                r = await client.chat.completions.create(
                    model=model,
                    messages=[
                        {
                            "role": "user",
                            "content": [
                                *(prefix or []),
                                image_part(b64),
                                {"type": "text", "text": text},
                            ],
                        }
                    ],
                    max_tokens=1,
                    temperature=0.0,
                    logprobs=True,
                    top_logprobs=10,
                    extra_body={"chat_template_kwargs": {"enable_thinking": False}},
                )
                return p_yes(r.choices[0].logprobs.content[0].top_logprobs)
            except Exception as exc:
                if attempt == 2:
                    print("verify failed:", exc, flush=True)
                else:
                    await asyncio.sleep(2**attempt)
        # None, not a neutral 0.5: on 2026-11-01 a dead vLLM engine turned 84% of the 122B test
        # scores into silent 0.5s. A dataset with any failed call is not written (run_split).
        return None


def class_names(dataset: str) -> list[str]:
    coco = json.loads((DATA / "rf100vl" / dataset / "test/_annotations.coco.json").read_text())
    return [c["name"] for c in sorted(coco["categories"], key=lambda c: c["id"])]


async def run_split(args, client, dataset: str, sem, img_sem) -> None:
    src = Path(args.pred) / dataset / f"{args.split}.jsonl"
    dest = Path(args.out) / dataset / f"{args.split}.jsonl"
    if not src.exists() or dest.exists():
        return
    names = class_names(dataset)
    desc = json.loads(Path(args.names_file).read_text())[dataset] if args.names_file else None
    coco = json.loads(
        (DATA / "rf100vl" / dataset / args.split / "_annotations.coco.json").read_text()
    )
    files = {f"{args.split}/{im['id']}": im["file_name"] for im in coco["images"]}
    recs = [json.loads(line) for line in src.read_text().splitlines() if line.strip()]
    prefixes = None
    if args.exemplars:  # same content first in every prompt of a class: prefix-cache friendly
        crops = await asyncio.to_thread(
            exemplar_crops, dataset, args.exemplars, args.context, args.min_side
        )
        prefixes = [
            [
                {"type": "text", "text": EXEMPLAR_INTRO.format(name=names[i])},
                *(image_part(b) for b in cs),
            ]
            if cs
            else []
            for i, cs in enumerate(crops)
        ]
    if args.limit:
        recs = recs[: args.limit]
    # Per-image resume (2026-11-20): images whose calls all succeeded are appended to a partial
    # file, so an engine death inside a large dataset no longer loses the finished images.
    partial = dest.with_suffix(".partial.jsonl")
    done: dict[str, dict] = {}
    if partial.exists():
        for line in partial.read_text().splitlines():
            if line.strip():
                o = json.loads(line)
                done[o["image_id"]] = o
    partial.parent.mkdir(parents=True, exist_ok=True)
    pf = partial.open("a")

    def prepare(rec: dict) -> list[tuple[str, str]]:  # CPU work, run in a worker thread
        path = DATA / "rf100vl" / dataset / args.split / "images" / files[rec["image_id"]]
        with Image.open(path) as im:
            image = ImageOps.exif_transpose(im).convert("RGB")
        items = []
        for box, lab in list(zip(rec["boxes"], rec["labels"]))[: args.topk]:
            if desc and len(desc[lab]) > 1:
                text = QUESTION_DESC.format(name=names[lab], desc="; ".join(desc[lab][1:]))
            else:
                text = QUESTION.format(name=names[lab])
            if prefixes and prefixes[lab]:
                what = text.split("inside the red rectangle ", 1)[1].split("?")[
                    0
                ]  # 'a "name" (desc)'
                text = EXEMPLAR_QUESTION.format(what=what)
            items.append((crop_with_box(image, box, args.context, args.min_side), text, lab))
        return items

    async def one(rec: dict) -> dict:
        if rec["image_id"] in done:
            return done[rec["image_id"]]
        # Bounded images in flight, decode/crop off the event loop: otherwise large test splits
        # decode every image serially before requests flow and the GPU idles (2026-10-31).
        async with img_sem:
            items = await asyncio.to_thread(prepare, rec)
            ps = await asyncio.gather(
                *(
                    ask(client, args.model, b, t, sem, prefixes[lab] if prefixes else None)
                    for b, t, lab in items
                )
            )
        o = {"image_id": rec["image_id"], "p_yes": [None if p is None else round(p, 4) for p in ps]}
        if all(p is not None for p in o["p_yes"]):
            pf.write(json.dumps(o) + "\n")
            pf.flush()
        return o

    try:
        out = await asyncio.gather(*(one(r) for r in recs))
    finally:
        pf.close()
    failed = sum(p is None for o in out for p in o["p_yes"])
    if failed:
        raise RuntimeError(f"{dataset} {args.split}: {failed} failed calls, not written")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text("\n".join(json.dumps(o) for o in out) + "\n")
    partial.unlink(missing_ok=True)
    print(f"verified {dataset} {args.split}: {len(out)} images", flush=True)


async def main_async(args) -> None:
    client = AsyncOpenAI(base_url=args.endpoint, api_key="none", timeout=600, max_retries=0)
    sem = asyncio.Semaphore(args.concurrency)
    img_sem = asyncio.Semaphore(max(8, args.concurrency // 8))
    asyncio.get_running_loop().set_default_executor(ThreadPoolExecutor(max_workers=24))
    ds = args.datasets
    names_all = Path(ds[1:]).read_text().split() if ds.startswith("@") else ds.split(",")
    si, sn = map(int, args.shard.split("/"))
    bad = []
    for dataset in names_all[si::sn]:
        if not await server_alive(client):
            raise SystemExit(f"server down before {dataset}: exit 3 so that the job restarts it")
        try:
            await run_split(args, client, dataset, sem, img_sem)
        except RuntimeError as exc:
            print("ERROR", exc, flush=True)
            bad.append(dataset)
    if bad:
        raise SystemExit(f"{len(bad)} dataset(s) not verified: {bad}")


async def server_alive(client: AsyncOpenAI) -> bool:
    try:
        await client.models.list()
        return True
    except Exception:
        return False


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--pred", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--split", default="valid")
    p.add_argument("--datasets", required=True)
    p.add_argument("--model", required=True, help="served model name")
    p.add_argument("--endpoint", default="http://127.0.0.1:8000/v1")
    p.add_argument("--topk", type=int, default=30)
    p.add_argument("--context", type=float, default=0.5, help="crop margin, × box size")
    p.add_argument("--min-side", type=int, default=224)
    p.add_argument("--concurrency", type=int, default=96)
    p.add_argument("--names-file", default=None, help="expand_names.py JSON: add descriptions")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument(
        "--exemplars",
        type=int,
        default=0,
        help="few-shot only: N train crops per class shown before the query (N <= 3)",
    )
    p.add_argument("--shard", default="0/1")
    asyncio.run(main_async(p.parse_args()))


if __name__ == "__main__":
    os.environ.setdefault("NO_PROXY", "127.0.0.1,localhost")
    main()
