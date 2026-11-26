"""Rewrite RF100-VL class names into detector-friendly phrases with an LLM (zero-shot: the LLM
sees only the list of class names of one dataset; no dataset name, domain or image).

Output: ``research/rf100vl_sota/name_expansions/<model>.json`` =
``{dataset: [[original name, alt 1, alt 2, ...] per class in category order]}``.
Token usage of every call is appended to ``research/rf100vl_sota/api_usage.jsonl``.

Public benchmark data only (rule 2: never run this on proprietary class lists).
Usage: python3 scripts/sota/expand_names.py --model mistral-large-4 [--datasets a,b]
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get("OVANNOT_DATA", Path(__file__).resolve().parents[2] / "data"))
OUT = ROOT / "research/rf100vl_sota"

PROMPT = """You help an open-vocabulary object detector (it understands short English noun \
phrases such as "red car" or "person wearing a helmet"). Below are the category names of ONE \
object-detection dataset, exactly as its annotators wrote them. Names can be codes, \
abbreviations, other languages or jargon.

For each category, write up to 3 short alternative noun phrases (2-6 words) that describe what \
the object LOOKS like, so that the detector can find it. Use the other names of the list as \
context to infer the domain. Keep categories distinguishable from each other. If a name is \
already a clear visual noun, give close synonyms. Do not invent categories.

Categories:
{names}

Answer with JSON only: {{"<category name>": ["phrase", ...], ...}} with every category exactly \
once, spelled exactly as given."""


def mistral_key() -> str:
    """MISTRAL_API_KEY, else ~/.vibe/.env, else ~/.config/mistral/api_key (mode 600). The same key serves Mistral
    Large 4 and GLM 5.3, chosen by the ``model`` field. Never printed or logged."""
    if os.environ.get("MISTRAL_API_KEY"):
        return os.environ["MISTRAL_API_KEY"]
    vibe = Path.home() / ".vibe/.env"  # Mistral Vibe's env file holds the owner's key
    if vibe.exists():
        for line in vibe.read_text().splitlines():
            if line.startswith("MISTRAL_API_KEY="):
                return line.split("=", 1)[1].strip().strip("'\"")
    return (Path.home() / ".config/mistral/api_key").read_text().strip()


def call(model: str, prompt: str) -> tuple[str, dict]:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "top_p": 1.0,
        "response_format": {"type": "json_object"},
    }
    # httpx, not urllib (urllib hangs behind the cluster's HTTPS proxy) nor curl (the key would
    # be visible on its command line)
    for attempt in range(5):
        try:
            r = httpx.post(
                "https://api.mistral.ai/v1/chat/completions",
                json=body,
                timeout=600,
                headers={"Authorization": f"Bearer {mistral_key()}"},
            )
            out = r.json()
            content = out["choices"][0]["message"]["content"]
        except (httpx.HTTPError, json.JSONDecodeError, KeyError, IndexError) as exc:
            print("retry", attempt, type(exc).__name__, r.text[:300] if "r" in locals() else "")
            time.sleep(5 * 2**attempt)
            continue
        if isinstance(content, list):  # reasoning models: thinking chunks + text chunks
            content = "".join(c.get("text", "") for c in content if c.get("type") == "text")
        return content, out.get("usage", {})
    raise RuntimeError("API failed")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="mistral-large-4")
    p.add_argument("--datasets", default="@" + str(OUT / "lists/all.txt"))
    args = p.parse_args()
    ds = args.datasets
    names_all = Path(ds[1:]).read_text().split() if ds.startswith("@") else ds.split(",")
    dest = OUT / "name_expansions" / f"{args.model}.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    done = json.loads(dest.read_text()) if dest.exists() else {}
    for dataset in names_all:
        if dataset in done:
            continue
        coco = json.loads((DATA / "rf100vl" / dataset / "test/_annotations.coco.json").read_text())
        names = [c["name"] for c in sorted(coco["categories"], key=lambda c: c["id"])]
        text, usage = call(args.model, PROMPT.format(names="\n".join(f"- {n}" for n in names)))
        with open(OUT / "api_usage.jsonl", "a") as f:
            f.write(
                json.dumps(
                    {"model": args.model, "task": "expand_names", "dataset": dataset, **usage}
                )
                + "\n"
            )
        try:
            alts = json.loads(text)
        except json.JSONDecodeError:
            alts = {}
        rows = []
        for n in names:
            extra = [a.strip() for a in alts.get(n, []) if isinstance(a, str) and a.strip()]
            rows.append([n] + [a for a in extra if a.lower() != n.lower()][:3])
        done[dataset] = rows
        dest.write_text(json.dumps(done, indent=1, ensure_ascii=False))
        print(dataset, sum(len(r) for r in rows), "phrases", usage)


if __name__ == "__main__":
    main()
