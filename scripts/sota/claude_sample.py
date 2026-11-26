"""Build a small verifier benchmark sample for an Anthropic model run through a sub-agent (CPU).

100 crops from the dev `valid` splits (10 true and 10 false candidate boxes per dev dataset,
seed 0), drawn from the `five` fusion's top-30 boxes, cropped and worded exactly as
`verify.py` does (red rectangle, question with the Mistral-expanded description). Writes, under
research/rf100vl_sota/claude_bench/:
- crops/<n>.jpg and questions.json  (what the sub-agent sees: no label, no dataset name);
- truth.json  (is the box a true positive, IoU >= 0.5 with a ground-truth box of its class) and
  the Qwen3.5-122B P(yes) for the same crop, read from the dev verify cache.
"""

from __future__ import annotations

import base64
import json
import random
import sys
import types
from pathlib import Path

from PIL import Image, ImageOps

sys.modules.setdefault("openai", types.SimpleNamespace(AsyncOpenAI=None))  # verify.py imports it
import verify  # noqa: E402  (same crops and wording as the Qwen verifier)
from evaluate import group, read_predictions  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
C = ROOT / "cache" / "sota"
OUT = ROOT / "research" / "rf100vl_sota" / "claude_bench"
NAMES = json.loads((ROOT / "research/rf100vl_sota/name_expansions/mistral-large-4.json").read_text())


def iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def main() -> None:
    rng = random.Random(0)
    (OUT / "crops").mkdir(parents=True, exist_ok=True)
    questions, truth = [], []
    for ds in group("dev"):
        coco = json.loads((verify.DATA / "rf100vl" / ds / "valid/_annotations.coco.json").read_text())
        cats = [c["id"] for c in sorted(coco["categories"], key=lambda c: c["id"])]
        names = [c["name"] for c in sorted(coco["categories"], key=lambda c: c["id"])]
        files = {f"valid/{im['id']}": im["file_name"] for im in coco["images"]}
        gt: dict[str, list] = {}
        for a in coco["annotations"]:
            x, y, w, h = a["bbox"]
            gt.setdefault(f"valid/{a['image_id']}", []).append((cats.index(a["category_id"]), [x, y, x + w, y + h]))
        pred = read_predictions(C / "fused/five" / ds / "valid.jsonl")
        ver = read_predictions(C / "verify/q122_five_desc" / ds / "valid.jsonl")
        pools = {True: [], False: []}
        for iid, rec in pred.items():
            for i, (box, lab) in enumerate(list(zip(rec["boxes"], rec["labels"]))[:30]):
                tp = any(g == lab and iou(box, gb) >= 0.5 for g, gb in gt.get(iid, []))
                pools[tp].append((iid, i, box, lab, ver[iid]["p_yes"][i]))
        for tp in (True, False):
            for iid, i, box, lab, p in rng.sample(pools[tp], min(10, len(pools[tp]))):
                n = len(questions)
                with Image.open(verify.DATA / "rf100vl" / ds / "valid/images" / files[iid]) as im:
                    image = ImageOps.exif_transpose(im).convert("RGB")
                b64 = verify.crop_with_box(image, box, 0.5, 224)
                (OUT / "crops" / f"{n:03d}.jpg").write_bytes(base64.b64decode(b64))
                desc = NAMES[ds][lab]
                text = (
                    verify.QUESTION_DESC.format(name=names[lab], desc="; ".join(desc[1:]))
                    if len(desc) > 1
                    else verify.QUESTION.format(name=names[lab])
                )
                questions.append({"id": n, "crop": f"crops/{n:03d}.jpg", "question": text})
                truth.append({"id": n, "dataset": ds, "true_positive": tp, "qwen122_p_yes": p})
    (OUT / "questions.json").write_text(json.dumps(questions, indent=1, ensure_ascii=False))
    (OUT / "truth.json").write_text(json.dumps(truth, indent=1))
    print(len(questions), "crops;", sum(t["true_positive"] for t in truth), "true positives")


if __name__ == "__main__":
    main()
