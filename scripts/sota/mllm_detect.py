"""MLLM-alone detection on RF100-VL (zero-shot: class names only): the MLLM sees one image and
the class list and answers JSON boxes with a label and a confidence.

Backends, both OpenAI-compatible chat completions over httpx:
- a local vLLM server (Qwen3-VL / Qwen3.5 / Qwen3.6; thinking disabled), run by
  ``mllm_detect.sbatch``;
- the Mistral API (``mistral-large-4``, ``zai-glm-5-3-flash``; public data only), run on the
  login node, at most 2 parallel requests (the API rate-limits more).

Coordinates: ``rel1000`` = relative 0-1000 xyxy (Qwen3-VL's native ``bbox_2d`` format, also
GLM-V's); ``pixel`` = absolute pixels of the image as sent (its size is given in the prompt).
Boxes without a score get 1.0; a tiny decreasing offset by answer order breaks score ties.

Output ``<out>/mllm_<tag>/<dataset>/<split>.jsonl`` in ``propose.py``'s format, plus
``<split>.meta.json`` (failed calls, truncated answers, tokens). A dataset with any failed call
is NOT written (its errors go to ``<split>.failed.json``), so rerunning the same command resumes
it; the script then exits 1 (exit 3 at once when the vLLM server stops answering /health, so the
sbatch wrapper can restart the server). ``--allow-failed`` restores the old behaviour (empty
predictions for failed calls, counted in the meta) for the Mistral API backend.

Subscription CLI backends (``mllm_cli.py``, login node): ``claude_cli`` (``claude -p --tools ""``,
model e.g. claude-sonnet-5-5) and ``codex_cli`` (``codex exec``, model gpt-5.6-sol; event log
audited, a run that used a tool is void and retried). Per-call usage goes to
``subscription_usage.jsonl``; Mistral API usage (with upper-bound $) to ``api_usage.jsonl``.

Every answer is appended as it arrives to ``<split>.cache.jsonl`` (raw answer, sent / original
size, usage, sandbox audit, keyed by model + prompt file + coords + size): a rerun makes calls
only for the missing images. ``--images LIST.json`` runs a fixed subset (mini-test lists),
merged into an existing prediction file. The prompt is frozen in ``prompts/mllm_detect_v1.json``.

Usage: python3 mllm_detect.py --backend {vllm,mistral,claude_cli,codex_cli} --model NAME --tag TAG
       [--endpoint URL] [--coords rel1000|pixel] [--datasets @list] [--split valid] [--limit 50]
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get("OVANNOT_DATA", Path(__file__).resolve().parents[2] / "data"))
OUT = ROOT / "cache/sota/proposals"
MAX_SIDE = 1280  # images are sent at most this large (most RF100-VL images are smaller)

# Frozen prompt file (--prompt-file). v1 = the 2026-11-02 prompt; its first sentence is the
# Qwen3-VL report's ODinW prompt (as in pipelines/p01_mllm_grounding_raw). COORDS: "rel1000" is
# Qwen3-VL's native format (no sentence); the other backends get it spelled out.
PROMPT_FILE = Path(__file__).resolve().parent / "prompts/mllm_detect_v1.json"
_P = json.loads(PROMPT_FILE.read_text())
PROMPT, COORDS = _P["user"], _P["coords"]
# Upper-bound list prices, USD per M tokens (in, out), for api_usage.jsonl; see question.txt Q14.
# TODO(verify) on the Mistral console: mistral.ai/pricing lists neither model (2026-11-19).
API_PRICES = {"mistral-large-4": (1.36, 4.18), "zai-glm-5-3-flash": (0.30, 1.00)}
CLI = ("claude_cli", "codex_cli")
# Offline re-reading conventions of saved raw answers (--reparse-from); never sent as prompts.
READ_ONLY = ["rel1000_yx", "pixel_yx"]


def fmt_names(prompt: dict, names: list[str]) -> str:
    """Class names as the prompt wants them: v1 ', '-joined (inside quotes), v2 a JSON list."""
    if prompt.get("names_format") == "json":
        return json.dumps(names, ensure_ascii=False)
    return ", ".join(names)


def norm(text: str) -> str:
    return re.sub(r"[\s_\-]+", " ", text.strip().lower())


def encode(path: Path, max_side: int = MAX_SIDE, max_pixels: int = 0) -> tuple:
    """JPEG base64 of the image (long side <= max_side, area <= max_pixels if > 0), sent size,
    original size."""
    with Image.open(path) as im:
        image = ImageOps.exif_transpose(im).convert("RGB")
    w0, h0 = image.size
    s = min(1.0, max_side / max(w0, h0))
    if max_pixels:
        s = min(s, (max_pixels / (w0 * h0)) ** 0.5)
    if s < 1.0:
        image = image.resize((round(w0 * s), round(h0 * s)))
    buf = io.BytesIO()
    image.save(buf, format="JPEG", quality=92)
    return base64.b64encode(buf.getvalue()).decode(), image.width, image.height, w0, h0


def parse(text: str) -> list[dict]:
    """Every flat JSON object of the answer: a list, a single object (Mistral Large 4 answers
    one object for one instance), a wrapper such as {"detections": [...]} or a cut tail."""
    out = []
    for m in re.finditer(r"\{[^{}]*\}", text):
        try:
            out.append(json.loads(m.group()))
        except json.JSONDecodeError:
            continue
    return out


def _sing(text: str) -> str:
    return " ".join(w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w
                    for w in text.split())  # fmt: skip


def match_label(label: str, by_key: dict, lenient: bool = False) -> int | None:
    """Class index of an answered label. strict: normalised exact match (v1 behaviour).
    lenient (round 2): then singular/plural-insensitive match, then the unique class name that
    appears as whole words inside the label ("open stoma" -> "open"); ambiguous -> None (so the
    joined-string answer "close, open" is still dropped)."""
    k = norm(label)
    if k in by_key or not lenient or not k:
        return by_key.get(k)
    sing = {_sing(n): i for n, i in by_key.items()}
    if _sing(k) in sing:
        return sing[_sing(k)]
    hits = {i for n, i in by_key.items() if n and re.search(rf"(?<!\w){re.escape(n)}(?!\w)", k)}
    hits |= {i for n, i in sing.items() if n and re.search(rf"(?<!\w){re.escape(n)}(?!\w)", _sing(k))}
    return hits.pop() if len(hits) == 1 else None


def to_boxes(items, names, coords, sent_wh, orig_wh, lenient=False) -> tuple[list, list, list]:
    by_key = {norm(n): i for i, n in enumerate(names)}
    (ws, hs), (w0, h0) = sent_wh, orig_wh
    boxes, scores, labels = [], [], []
    for rank, it in enumerate(items):
        box = it.get("bbox_2d") or it.get("box_2d") or it.get("bbox") or it.get("box")
        lab = match_label(str(it.get("label", "")), by_key, lenient)
        if lab is None or not isinstance(box, list) or len(box) != 4:
            continue
        try:
            x0, y0, x1, y1 = (float(v) for v in box)
            if coords.endswith("_yx"):  # Gemini-style [ymin, xmin, ymax, xmax]
                x0, y0, x1, y1 = y0, x0, y1, x1
            score = float(it.get("score", 1.0))
        except (TypeError, ValueError):
            continue
        if coords.startswith("rel1000"):
            x0, x1 = x0 / 1000 * w0, x1 / 1000 * w0
            y0, y1 = y0 / 1000 * h0, y1 / 1000 * h0
        else:
            x0, x1 = x0 * w0 / ws, x1 * w0 / ws
            y0, y1 = y0 * h0 / hs, y1 * h0 / hs
        x0, x1 = sorted((max(0.0, min(w0, x0)), max(0.0, min(w0, x1))))
        y0, y1 = sorted((max(0.0, min(h0, y0)), max(0.0, min(h0, y1))))
        if x1 - x0 < 1 or y1 - y0 < 1:
            continue
        boxes.append([round(x0, 2), round(y0, 2), round(x1, 2), round(y1, 2)])
        scores.append(round(max(0.0, min(1.0, score)) - 1e-4 * rank, 6))
        labels.append(lab)
    return boxes, scores, labels


def chat(args, key: str | None, b64: str, text: str) -> tuple[str, str, dict]:
    if args.backend in CLI:  # subscription CLIs (mllm_cli.py): usage also carries the audit
        import mllm_cli

        err = ""
        for attempt in range(3):
            try:
                if args.backend == "claude_cli":
                    ans, fin, use, audit = mllm_cli.claude_call(
                        args.model, args.prompt["claude_system"], text, b64, effort=args.effort
                    )
                else:
                    ans, fin, use, audit = mllm_cli.codex_call(
                        args.model,
                        args.prompt["codex_prefix"] + text,
                        b64,
                        effort=args.effort or "medium",
                    )
                use.update(
                    prompt_tokens=use["input_tokens"],
                    completion_tokens=use["output_tokens"],
                    audit=audit,
                    attempts=attempt + 1,
                )
                return ans, fin, use
            except Exception as exc:  # incl. a voided (sandbox-violating) codex run
                err = f"{type(exc).__name__}: {str(exc)[:300]}"
                print(f"  retry {attempt + 1}: {err}", flush=True)
                time.sleep(10 * 2**attempt)
        raise RuntimeError(err)
    body = {
        "model": args.model,
        "temperature": 0.0,
        "top_p": 1.0,  # the Mistral API refuses greedy sampling with its default top_p
        "max_tokens": args.max_tokens,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                    {"type": "text", "text": text},
                ],
            }
        ],
    }
    if args.backend == "vllm":
        body["chat_template_kwargs"] = {"enable_thinking": False}
    if args.backend == "mistral" and args.effort:  # GLM 5.3 flash: low | high | max
        body["reasoning_effort"] = args.effort
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    err = ""
    for attempt in range(5):
        try:
            r = httpx.post(
                f"{args.endpoint}/chat/completions", json=body, headers=headers, timeout=900
            )
            d = r.json()
            if "choices" not in d:  # e.g. 429: keep the API's message
                raise RuntimeError(f"HTTP {r.status_code}: {str(d)[:200]}")
            msg = d["choices"][0]["message"]["content"]
            if isinstance(msg, list):  # reasoning models: thinking chunks + text chunks
                msg = "".join(c.get("text", "") for c in msg if c.get("type") == "text")
            return msg or "", d["choices"][0].get("finish_reason", ""), d.get("usage", {})
        except Exception as exc:  # retried; the caller counts a final failure
            err = f"{type(exc).__name__}: {str(exc)[:200]}"
            time.sleep(5 * 2**attempt)
    raise RuntimeError(err)


def server_alive(endpoint: str) -> bool:
    """vLLM's /health (the endpoint without /v1); True for non-vLLM endpoints."""
    if not endpoint.startswith("http://127.0.0.1"):
        return True
    try:
        return httpx.get(endpoint.rsplit("/v1", 1)[0] + "/health", timeout=30).status_code == 200
    except Exception:
        return False


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--backend", required=True, choices=["vllm", "mistral", *CLI])
    p.add_argument("--model", required=True)
    p.add_argument("--tag", required=True)
    p.add_argument("--endpoint", default="https://api.mistral.ai/v1")
    p.add_argument("--coords", default="rel1000", choices=sorted(COORDS) + READ_ONLY)
    p.add_argument(
        "--reparse-from", default=None, help="TAG: re-read its saved raw answers (no calls)"
    )
    p.add_argument("--datasets", default=None, help="@file or a,b (default: dev, or --images')")
    p.add_argument(
        "--images",
        type=Path,
        default=None,
        help="JSON {dataset: [image_id]} (e.g. research/rf100vl_sota/lists/mt5_test.json): "
        "run exactly these images (merged into an existing prediction file)",
    )
    p.add_argument("--prompt-file", type=Path, default=PROMPT_FILE)
    p.add_argument("--max-side", type=int, default=MAX_SIDE)
    p.add_argument("--max-pixels", type=int, default=0, help="area cap of the sent image")
    p.add_argument("--effort", default=None, help="claude / codex / Mistral-API effort")
    p.add_argument("--who", default="?", help="workstream id for the usage logs")
    p.add_argument("--split", default="valid")
    p.add_argument("--limit", type=int, default=0, help="first N images per dataset (0 = all)")
    p.add_argument("--max-tokens", type=int, default=8192)
    p.add_argument(
        "--lenient", action="store_true", help="lenient label matching (match_label), parse only"
    )
    p.add_argument("--concurrency", type=int, default=0, help="default: 64 vllm, 2 mistral")
    p.add_argument(
        "--dataset-workers", type=int, default=1, help="datasets processed at the same time"
    )
    p.add_argument(
        "--allow-failed", action="store_true", help="write datasets with failed calls (empty)"
    )
    args = p.parse_args()
    key = None
    if args.backend == "mistral" and not args.reparse_from:
        from expand_names import mistral_key

        key = mistral_key()
    conc = args.concurrency or {"vllm": 64, "claude_cli": 6, "codex_cli": 4}.get(args.backend, 2)
    args.prompt = json.loads(args.prompt_file.read_text())
    subset = json.loads(args.images.read_text()) if args.images else None
    ds = args.datasets or (
        ",".join(subset) if subset else "@" + str(ROOT / "research/rf100vl_sota/lists/dev.txt")
    )
    datasets = Path(ds[1:]).read_text().split() if ds.startswith("@") else ds.split(",")
    usage_log = ROOT / "research/rf100vl_sota/api_usage.jsonl"
    sub_log = ROOT / "research/rf100vl_sota/subscription_usage.jsonl"
    today = time.strftime("%Y-%m-%d")
    # per-image cache key: an answer is reused only for the same model, prompt and coordinates
    cache_key = [args.model, args.prompt_file.name, args.coords, args.max_side, args.max_pixels]
    cache_key += [args.effort] if args.effort else []
    lock = threading.Lock()
    bad: list[str] = []
    dead = threading.Event()

    def run_dataset(dataset: str) -> None:
        root = DATA / "rf100vl" / dataset / args.split
        coco = json.loads((root / "_annotations.coco.json").read_text())
        names = [c["name"] for c in sorted(coco["categories"], key=lambda c: c["id"])]
        ims = coco["images"]
        if subset is not None:
            keep = set(subset.get(dataset, []))
            ims = [im for im in ims if f"{args.split}/{im['id']}" in keep]
        ims = ims[: args.limit or None]
        dest = OUT / f"mllm_{args.tag}" / dataset / f"{args.split}.jsonl"
        previous: dict[str, dict] = {}
        if dest.exists():
            previous = {r["image_id"]: r for r in map(json.loads, dest.read_text().splitlines())}
            if all(f"{args.split}/{im['id']}" in previous for im in ims):
                return
        dest.parent.mkdir(parents=True, exist_ok=True)
        # per-image cache of raw answers (resumable; parsing can be redone offline from it)
        cache_f = dest.with_suffix(".cache.jsonl")
        cache = {}
        if cache_f.exists():
            for line in cache_f.read_text().splitlines():
                c = json.loads(line)
                if c.get("key") == cache_key:
                    cache[c["image_id"]] = c
        if args.reparse_from:
            src = OUT / f"mllm_{args.reparse_from}" / dataset / f"{args.split}.raw.jsonl"
            reparse = {
                r["image_id"]: r["raw"] for r in map(json.loads, src.read_text().splitlines())
            }

        def one(im: dict) -> tuple[dict, dict]:
            b64, ws, hs, w0, h0 = encode(
                root / "images" / im["file_name"], args.max_side, args.max_pixels
            )
            text = args.prompt["user"].format(
                names=fmt_names(args.prompt, names),
                coords=args.prompt["coords"].get(args.coords, "").format(w=ws, h=hs),
            )
            rec = {"image_id": f"{args.split}/{im['id']}", "boxes": [], "scores": [], "labels": []}
            if args.reparse_from:
                answer, finish, usage = reparse[rec["image_id"]], "", {}
            elif rec["image_id"] in cache:  # resumed: no new call, no new usage
                c = cache[rec["image_id"]]
                answer, finish, usage = c["raw"], c["finish"], {}
            else:
                if dead.is_set():  # server down: fail fast, the wrapper restarts it
                    return rec, {"failed": 1, "error": "server not healthy"}
                try:
                    answer, finish, usage = chat(args, key, b64, text)
                except RuntimeError as exc:
                    if not server_alive(args.endpoint):
                        dead.set()
                    return rec, {"failed": 1, "error": str(exc)}
                entry = {
                    "image_id": rec["image_id"],
                    "key": cache_key,
                    "raw": answer,
                    "finish": finish,
                    "sent_wh": [ws, hs],
                    "orig_wh": [w0, h0],
                    "usage": {k: v for k, v in usage.items() if k != "audit"},
                    "audit": usage.get("audit"),
                    "date": today,
                }
                with lock:
                    with cache_f.open("a") as f:
                        f.write(json.dumps(entry) + "\n")
                    if args.backend in CLI:
                        with sub_log.open("a") as f:
                            f.write(
                                json.dumps(
                                    {
                                        "date": today,
                                        "who": args.who,
                                        "task": f"mllm_detect {args.tag}",
                                        "model": (usage.get("audit") or {}).get("model")
                                        or args.model,
                                        "image": f"{dataset}/{rec['image_id']}",
                                        "input_tokens": usage["input_tokens"],
                                        "output_tokens": usage["output_tokens"],
                                        "usd_equiv": usage["usd_equiv"],
                                    }
                                )
                                + "\n"
                            )
            b, s, lab = to_boxes(
                parse(answer), names, args.coords, (ws, hs), (w0, h0), args.lenient
            )
            rec.update(boxes=b, scores=s, labels=lab)
            return rec, {
                "failed": 0,
                "truncated": int(finish == "length"),
                "usage": usage,
                "raw": answer,
            }

        t0 = time.time()
        with ThreadPoolExecutor(conc) as pool:
            out = list(pool.map(one, ims))
        n_failed = sum(m["failed"] for _, m in out)
        if n_failed and not args.allow_failed:
            errs = [m["error"] for _, m in out if m["failed"]]
            fail = {"failed": n_failed, "images": len(out), "errors": errs[:10]}
            dest.with_suffix(".failed.json").write_text(json.dumps(fail, indent=1))
            print(
                f"FAILED {args.tag} {dataset}: {n_failed}/{len(out)} calls failed, "
                f"not written: {errs[:1]}",
                flush=True,
            )
            with lock:
                bad.append(dataset)
            return
        dest.with_suffix(".failed.json").unlink(missing_ok=True)
        merged = previous | {r["image_id"]: r for r, _ in out}  # earlier subsets are kept
        dest.write_text("".join(json.dumps(r) + "\n" for r in merged.values()))
        raw_f = dest.with_suffix(".raw.jsonl")
        raw = {}
        if previous and raw_f.exists():
            raw = {x["image_id"]: x for x in map(json.loads, raw_f.read_text().splitlines())}
        raw |= {r["image_id"]: {"image_id": r["image_id"], "raw": m.get("raw", "")} for r, m in out}
        raw_f.write_text("".join(json.dumps(x) + "\n" for x in raw.values()))
        meta = {
            "model": args.model,
            "coords": args.coords,
            "prompt_file": args.prompt_file.name,
            "sent_size": {"max_side": args.max_side, "max_pixels": args.max_pixels},
            "subset": args.images.name if args.images else None,
            "images": len(out),
            "cached": sum(f"{args.split}/{im['id']}" in cache for im in ims),
            "cli_retries": sum(m.get("usage", {}).get("attempts", 1) - 1 for _, m in out),
            "failed": sum(m["failed"] for _, m in out),
            "truncated": sum(m.get("truncated", 0) for _, m in out),
            "errors": [m["error"] for _, m in out if m["failed"]][:5],
            "prompt_tokens": sum(m.get("usage", {}).get("prompt_tokens", 0) for _, m in out),
            "completion_tokens": sum(
                m.get("usage", {}).get("completion_tokens", 0) for _, m in out
            ),
            "seconds": round(time.time() - t0, 1),
        }
        dest.with_suffix(".meta.json").write_text(json.dumps(meta, indent=1))
        if args.backend == "mistral" and not args.reparse_from:
            with lock, usage_log.open("a") as f:
                f.write(
                    json.dumps(
                        {
                            "date": today,
                            "who": args.who,
                            "task": f"mllm_detect {args.tag}",
                            "model": args.model,
                            "dataset": dataset,
                            "prompt_tokens": meta["prompt_tokens"],
                            "completion_tokens": meta["completion_tokens"],
                            # upper-bound list prices (API_PRICES), TODO(verify)
                            "usd": round(
                                sum(
                                    n * pr / 1e6
                                    for n, pr in zip(
                                        (meta["prompt_tokens"], meta["completion_tokens"]),
                                        API_PRICES.get(args.model, (0.0, 0.0)),
                                        strict=True,
                                    )
                                ),
                                5,
                            ),
                        }
                    )
                    + "\n"
                )
        print(
            f"{args.tag} {dataset}: {len(out)} images, "
            f"{sum(len(r['boxes']) for r, _ in out)} boxes, "
            f"failed {meta['failed']}, truncated {meta['truncated']}, {meta['seconds']}s",
            flush=True,
        )

    with ThreadPoolExecutor(max(1, args.dataset_workers)) as dpool:
        futures = [dpool.submit(run_dataset, d) for d in datasets]
        for f in futures:
            f.result()  # re-raise any unexpected error
            if dead.is_set() or (bad and not server_alive(args.endpoint)):
                print("vLLM server is not healthy: exiting 3 (restart and resume)", flush=True)
                os._exit(3)  # do not wait for the queued datasets
    if bad:
        print(f"{len(bad)} dataset(s) with failed calls, not written: {bad}", flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
