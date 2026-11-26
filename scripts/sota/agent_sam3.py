"""Agent + SAM 3 prompt-refinement loop (few-shot setting: class names + the 10-shot `train`
split, whose labels the agent may use; `valid`/`test` labels are never read here).

An agent (an MLLM through the Mistral API, or a Claude sub-agent driving ``eval`` by hand) edits
the text phrases SAM 3 is prompted with, one list per class. Each round the phrases are run on the
10-shot ``train`` images by ``sam3_prompt_server.py`` (GPU job), the boxes of a class's phrases
are merged with WBF (IoU 0.7, as ``sam3_mx_self`` in ``zs_top.sh``), and per-class AP on the
shots is reported, with overlays of the worst classes (ground truth green, predictions red).
Per class, the phrase set with the best train AP over all rounds is kept (ties: earlier round).

Subcommands (CPU, login node, after ``source research/rf100vl_sota/env.sh``):
  init  DATASET --out FILE.json            round-0 prompts: name + Mistral-expanded phrases
  eval  DATASET --prompts FILE.json [--out-dir DIR] [--history FILE.jsonl]
                                           train-shot AP table (+ overlays, + history line)
  best  --history FILE.jsonl --out FILE.json   best phrase set per class over the history
  loop  DATASET --model zai-glm-5-3-flash|mistral-large-4 [--rounds 4]
                                           API agent; writes research/rf100vl_sota/agent_sam3/<model>
  final DATASET --prompts FILE.json --tag TAG   run on `valid`, write
                                           cache/sota/proposals/sam3_agent_<TAG>/<dataset>/valid.jsonl
Then: uv run python scripts/sota/evaluate.py --pred $P/sam3_agent_<TAG> --split valid --group dev
"""

from __future__ import annotations

import argparse
import base64
import contextlib
import io
import json
import os
import re
import sys
import time
from copy import deepcopy
from pathlib import Path

import httpx
import numpy as np
from PIL import Image, ImageDraw, ImageOps
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

sys.path.insert(0, str(Path(__file__).resolve().parent))
from expand_names import mistral_key
from fuse import fuse_image

ROOT = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get("OVANNOT_DATA", Path(__file__).resolve().parents[2] / "data"))
R = ROOT / "research/rf100vl_sota"
OUT = R / "agent_sam3"
PROPOSALS = ROOT / "cache/sota/proposals"
SERVER = ROOT / "cache/sota/agent/server.txt"
MAX_DETS = (1, 10, 500)
FUSE_IOU = 0.7


# ---------------------------------------------------------------- data and SAM 3 server


def load_split(dataset: str, split: str) -> dict:
    return json.loads((DATA / "rf100vl" / dataset / split / "_annotations.coco.json").read_text())


def class_names(dataset: str) -> list[str]:
    coco = load_split(dataset, "train")
    return [c["name"] for c in sorted(coco["categories"], key=lambda c: c["id"])]


def detect(dataset: str, split: str, phrases: list[str]) -> dict:
    url = "http://" + SERVER.read_text().split()[0] + "/detect"
    # trust_env=False: the cluster proxy must not see compute-node traffic
    with httpx.Client(trust_env=False, timeout=3600) as c:
        r = c.post(url, json={"dataset": dataset, "split": split, "phrases": phrases})
        r.raise_for_status()
        return r.json()["images"]


def predict(dataset: str, split: str, prompts: dict[str, list[str]]) -> dict[str, dict]:
    """{image_id: propose.py record}: per class, the boxes of all its phrases merged by WBF."""
    names = class_names(dataset)
    phrases = sorted({ph for n in names for ph in prompts.get(n, [n])})
    raw = detect(dataset, split, phrases)
    out = {}
    for iid, per_ph in raw.items():
        rec = {"boxes": [], "scores": [], "labels": []}
        for c, n in enumerate(names):
            for ph in dict.fromkeys(prompts.get(n, [n])):
                r = per_ph[ph]
                rec["boxes"] += r["boxes"]
                rec["scores"] += r["scores"]
                rec["labels"] += [c] * len(r["scores"])
        out[iid] = fuse_image([rec], np.array([1.0]), "wbf", FUSE_IOU, 500)
    return out


# ---------------------------------------------------------------- scoring on the shots


def per_class_metrics(coco: dict, split: str, preds: dict[str, dict]) -> dict:
    """Per-class AP, AP50 (COCO, maxDets 500, as evaluate.py), #pred >= 0.3, #GT; and mAP."""
    cats = [c["id"] for c in sorted(coco["categories"], key=lambda c: c["id"])]
    names = {c["id"]: c["name"] for c in coco["categories"]}
    results = []
    for im in coco["images"]:
        rec = preds.get(f"{split}/{im['id']}")
        if rec is None:
            continue
        for (x0, y0, x1, y1), s, lab in zip(rec["boxes"], rec["scores"], rec["labels"]):
            results.append(
                {
                    "image_id": im["id"],
                    "category_id": cats[lab],
                    "bbox": [x0, y0, x1 - x0, y1 - y0],
                    "score": s,
                }
            )
    n_gt = {cid: 0 for cid in cats}
    for a in coco["annotations"]:
        n_gt[a["category_id"]] += 1
    n_pred = {cid: 0 for cid in cats}
    for r in results:
        n_pred[r["category_id"]] += r["score"] >= 0.3
    per = {}
    prec = None
    if results:
        with contextlib.redirect_stdout(io.StringIO()):
            gt = COCO()
            gt.dataset = deepcopy(coco)
            gt.createIndex()
            ev = COCOeval(gt, gt.loadRes(results), "bbox")
            ev.params.maxDets = list(MAX_DETS)
            ev.evaluate()
            ev.accumulate()
        prec = ev.eval["precision"][:, :, :, 0, -1]
        cat_index = {cid: k for k, cid in enumerate(ev.params.catIds)}

    def m(p: np.ndarray) -> float:
        return float(p[p > -1].mean()) if (p > -1).any() else 0.0

    for cid in cats:
        if n_gt[cid] == 0:
            continue
        k = cat_index[cid] if prec is not None else None
        per[names[cid]] = {
            "AP": round(100 * m(prec[:, :, k]), 1) if k is not None else 0.0,
            "AP50": round(100 * m(prec[:1, :, k]), 1) if k is not None else 0.0,
            "n_pred_0.3": n_pred[cid],
            "n_gt": n_gt[cid],
        }
    mean = float(np.mean([v["AP"] for v in per.values()])) if per else 0.0
    return {"mAP": round(mean, 2), "per_class": per}


def table(metrics: dict, prompts: dict[str, list[str]]) -> str:
    rows = ["| class | AP | AP50 | #pred>=0.3 | #GT | phrases |", "|---|---:|---:|---:|---:|---|"]
    for n, v in metrics["per_class"].items():
        rows.append(
            f"| {n} | {v['AP']} | {v['AP50']} | {v['n_pred_0.3']} | {v['n_gt']} | "
            + "; ".join(prompts.get(n, [n]))
            + " |"
        )
    rows.append(f"\nmean AP over {len(metrics['per_class'])} classes with shots: {metrics['mAP']}")
    return "\n".join(rows)


def overlays(
    dataset: str,
    coco: dict,
    preds: dict,
    metrics: dict,
    out_dir: Path,
    n_classes: int = 3,
    n_images: int = 2,
) -> list[Path]:
    """Worst classes (lowest train AP): images with their ground truth (green) and that class's
    top predictions (red, with score). Returns the PNG paths."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for f in out_dir.glob("*.jpg"):
        f.unlink()
    cats = sorted(coco["categories"], key=lambda c: c["id"])
    idx = {c["name"]: k for k, c in enumerate(cats)}
    files = {im["id"]: im["file_name"] for im in coco["images"]}
    worst = sorted(metrics["per_class"].items(), key=lambda kv: kv[1]["AP"])[:n_classes]
    paths = []
    for name, _ in worst:
        k = idx[name]
        cid = cats[k]["id"]
        img_ids = list(
            dict.fromkeys(a["image_id"] for a in coco["annotations"] if a["category_id"] == cid)
        )
        for iid in img_ids[:n_images]:
            with Image.open(DATA / "rf100vl" / dataset / "train/images" / files[iid]) as im:
                image = ImageOps.exif_transpose(im).convert("RGB")
            scale = min(1.0, 768 / max(image.size))
            image = image.resize((round(image.width * scale), round(image.height * scale)))
            d = ImageDraw.Draw(image)
            lw = max(2, round(max(image.size) / 300))
            for a in coco["annotations"]:
                if a["image_id"] == iid and a["category_id"] == cid:
                    x, y, w, h = (v * scale for v in a["bbox"])
                    d.rectangle([x, y, x + w, y + h], outline=(0, 255, 0), width=lw)
            rec = preds.get(f"train/{iid}", {"boxes": [], "scores": [], "labels": []})
            mine = [
                (b, s) for b, s, lab in zip(rec["boxes"], rec["scores"], rec["labels"]) if lab == k
            ]
            for b, s in sorted(mine, key=lambda t: -t[1])[:10]:
                if s < 0.05:
                    break
                x0, y0, x1, y1 = (v * scale for v in b)
                d.rectangle([x0, y0, x1, y1], outline=(255, 0, 0), width=lw)
                d.text((x0 + 2, y0 + 2), f"{s:.2f}", fill=(255, 0, 0))
            safe = re.sub(r"[^A-Za-z0-9_-]+", "_", name)[:40]
            p = out_dir / f"{safe}_{iid}.jpg"
            image.save(p, quality=88)
            paths.append(p)
    return paths


def run_eval(
    dataset: str,
    prompts: dict[str, list[str]],
    out_dir: Path | None,
    history: Path | None,
    tag: str = "",
) -> tuple[dict, list[Path]]:
    coco = load_split(dataset, "train")
    preds = predict(dataset, "train", prompts)
    met = per_class_metrics(coco, "train", preds)
    paths = overlays(dataset, coco, preds, met, out_dir) if out_dir else []
    if history:
        history.parent.mkdir(parents=True, exist_ok=True)
        with history.open("a") as f:
            f.write(json.dumps({"tag": tag, "prompts": prompts, "metrics": met}) + "\n")
    return met, paths


def best_from_history(dataset: str, history: list[dict]) -> tuple[dict, dict]:
    """Per class, the phrase set of the round with the highest train AP (ties: earliest)."""
    best, best_ap = {}, {}
    for h in history:
        for n in class_names(dataset):
            ap = h["metrics"]["per_class"].get(n, {}).get("AP")
            ph = h["prompts"].get(n, [n])
            if n not in best or (ap is not None and (best_ap[n] is None or ap > best_ap[n])):
                best[n], best_ap[n] = ph, ap
    return best, best_ap


def mean_ap(best_ap: dict) -> float:
    vals = [v for v in best_ap.values() if v is not None]  # classes without shots: no AP
    return round(float(np.mean(vals)), 2) if vals else 0.0


def init_prompts(dataset: str) -> dict[str, list[str]]:
    mx = json.loads((R / "name_expansions/mistral-large-4.json").read_text())[dataset]
    names = class_names(dataset)
    assert [r[0] for r in mx] == names, dataset
    return {r[0]: list(dict.fromkeys(r)) for r in mx}


# ---------------------------------------------------------------- API agent

SYSTEM = """You tune the text prompts of SAM 3, an open-vocabulary object detector. SAM 3 takes \
one short English noun phrase at a time (e.g. "yellow excavator", "person wearing a helmet") \
and returns boxes with scores. Each class of the dataset below is detected with a list of 1-4 \
phrases; the boxes of all phrases of a class are merged. The goal is the highest COCO AP \
(IoU 0.5-0.95) per class, measured on a few annotated example images of this dataset.

How to improve a class: describe what the annotated object LOOKS like in these images (shape, \
colour, material, context, viewpoint), match what the annotators boxed (whole object or a part, \
one box per instance or per group), avoid phrases that fire on other classes or on background, \
and drop phrases that only add false positives. Phrases must stay short noun phrases."""

ROUND = """Dataset classes (exact names): {names}

Current results on the annotated example images (AP and AP50 in %, #pred>=0.3 = predicted boxes \
with score >= 0.3, #GT = annotated boxes):
{table}

History of earlier phrase sets per class (train AP):
{history}

The attached images show, for the {k} weakest classes, annotated boxes in GREEN and that \
class's top predicted boxes in RED with their score. Image captions: {captions}

Propose new phrase lists for the classes you think you can improve (at most 4 phrases each). \
Answer with JSON only: {{"<exact class name>": ["phrase", ...], ...}}; omit classes to keep \
their current phrases."""


def call_api(model: str, content: list, usage_tag: dict) -> str:
    body = {
        "model": model,
        "temperature": 0,
        "top_p": 1,  # the API refuses greedy sampling with its default top_p
        "max_tokens": 16384,
        "response_format": {"type": "json_object"},
        "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": content}],
    }
    err = ""
    for attempt in range(6):
        try:
            r = httpx.post(
                "https://api.mistral.ai/v1/chat/completions",
                json=body,
                timeout=600,
                headers={"Authorization": f"Bearer {mistral_key()}"},
            )
            d = r.json()
            if "choices" not in d:
                raise RuntimeError(f"HTTP {r.status_code}: {str(d)[:200]}")
            with (R / "api_usage.jsonl").open("a") as f:
                f.write(
                    json.dumps(
                        {"task": "agent_sam3", "model": model, **usage_tag, **d.get("usage", {})}
                    )
                    + "\n"
                )
            text = d["choices"][0]["message"]["content"]
            if isinstance(text, list):  # reasoning models: thinking chunks + text chunks
                text = "".join(c.get("text", "") for c in text if c.get("type") == "text")
            return text
        except Exception as exc:  # retried with backoff (rate limits)
            err = f"{type(exc).__name__}: {str(exc)[:200]}"
            time.sleep(10 * 2**attempt)
    raise RuntimeError(err)


def parse_edits(text: str, names: list[str]) -> dict[str, list[str]]:
    try:
        obj = json.loads(text[text.find("{") : text.rfind("}") + 1])
    except json.JSONDecodeError:
        return {}
    by_low = {n.lower(): n for n in names}
    edits = {}
    for k, v in obj.items():
        n = k if k in names else by_low.get(str(k).strip().lower())
        if n and isinstance(v, list):
            ph = [p.strip() for p in v if isinstance(p, str) and 0 < len(p.strip()) <= 80][:4]
            if ph:
                edits[n] = list(dict.fromkeys(ph))
    return edits


def loop(dataset: str, model: str, rounds: int) -> dict:
    names = class_names(dataset)
    work = OUT / model / dataset
    hist_file = work / "history.jsonl"
    if hist_file.exists():
        hist_file.unlink()
    prompts = init_prompts(dataset)
    history = []
    for r in range(rounds + 1):
        met, paths = run_eval(dataset, prompts, work / f"overlays_r{r}", hist_file, tag=f"r{r}")
        history.append({"tag": f"r{r}", "prompts": prompts, "metrics": met})
        best, best_ap = best_from_history(dataset, history)
        print(
            f"{model} {dataset} round {r}: train mAP {met['mAP']} "
            f"(best-per-class {mean_ap(best_ap)})",
            flush=True,
        )
        if r == rounds:
            break
        hist_txt = "\n".join(
            f"- {n}: "
            + " | ".join(
                f"r{i}: {'; '.join(h['prompts'].get(n, [n]))} "
                f"-> {h['metrics']['per_class'][n]['AP']}"
                for i, h in enumerate(history)
                if n in h["metrics"]["per_class"]
            )
            for n in names
            if n in met["per_class"]
        )
        captions = ", ".join(p.stem.rsplit("_", 1)[0] for p in paths)
        text = ROUND.format(
            names=json.dumps(names),
            table=table(met, prompts),
            history=hist_txt,
            k=len({p.stem.rsplit("_", 1)[0] for p in paths}),
            captions=captions,
        )
        content = [{"type": "text", "text": text}] + [
            {
                "type": "image_url",
                "image_url": "data:image/jpeg;base64," + base64.b64encode(p.read_bytes()).decode(),
            }
            for p in paths
        ]
        edits = parse_edits(call_api(model, content, {"dataset": dataset, "round": r}), names)
        prompts = {**best, **edits}  # edit on top of the best phrases so far
        print(f"  edits for {len(edits)} classes", flush=True)
    best, best_ap = best_from_history(dataset, history)
    res = {
        "dataset": dataset,
        "model": model,
        "rounds": rounds,
        "train_mAP_per_round": [h["metrics"]["mAP"] for h in history],
        "best_train_mAP": mean_ap(best_ap),
        "best_prompts": best,
        "best_train_AP": best_ap,
    }
    (OUT / model / f"{dataset}.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    return res


# ---------------------------------------------------------------- final run on valid


def final(dataset: str, prompts: dict[str, list[str]], tag: str) -> Path:
    preds = predict(dataset, "valid", prompts)
    dest = PROPOSALS / f"sam3_agent_{tag}" / dataset / "valid.jsonl"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text("\n".join(json.dumps({"image_id": i, **r}) for i, r in preds.items()) + "\n")
    return dest


def read_prompts(path: str) -> dict[str, list[str]]:
    obj = json.loads(Path(path).read_text())
    return obj.get("best_prompts", obj)  # a loop result file or a plain {class: [phrases]}


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("init")
    a.add_argument("dataset")
    a.add_argument("--out", required=True)
    a = sub.add_parser("eval")
    a.add_argument("dataset")
    a.add_argument("--prompts", required=True)
    a.add_argument("--out-dir")
    a.add_argument("--history")
    a.add_argument("--tag", default="")
    a = sub.add_parser("best")
    a.add_argument("dataset")
    a.add_argument("--history", required=True)
    a.add_argument("--out", required=True)
    a = sub.add_parser("loop")
    a.add_argument("dataset")
    a.add_argument("--model", required=True, choices=["zai-glm-5-3-flash", "mistral-large-4"])
    a.add_argument("--rounds", type=int, default=4)
    a = sub.add_parser("final")
    a.add_argument("dataset")
    a.add_argument("--prompts", required=True)
    a.add_argument("--tag", required=True)
    args = p.parse_args()

    if args.cmd == "init":
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(
            json.dumps(init_prompts(args.dataset), indent=1, ensure_ascii=False)
        )
    elif args.cmd == "eval":
        prompts = read_prompts(args.prompts)
        met, paths = run_eval(
            args.dataset,
            prompts,
            Path(args.out_dir) if args.out_dir else None,
            Path(args.history) if args.history else None,
            args.tag,
        )
        print(table(met, prompts))
        for pth in paths:
            print("overlay:", pth)
    elif args.cmd == "best":
        hist = [json.loads(x) for x in Path(args.history).read_text().splitlines() if x.strip()]
        best, best_ap = best_from_history(args.dataset, hist)
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(
            json.dumps(
                {
                    "dataset": args.dataset,
                    "best_prompts": best,
                    "best_train_AP": best_ap,
                    "best_train_mAP": mean_ap(best_ap),
                    "train_mAP_per_round": [h["metrics"]["mAP"] for h in hist],
                },
                indent=1,
                ensure_ascii=False,
            )
        )
        print("best-per-class train mAP", mean_ap(best_ap))
    elif args.cmd == "loop":
        res = loop(args.dataset, args.model, args.rounds)
        print(json.dumps({k: res[k] for k in ("train_mAP_per_round", "best_train_mAP")}))
    elif args.cmd == "final":
        print(final(args.dataset, read_prompts(args.prompts), args.tag))


if __name__ == "__main__":
    main()
