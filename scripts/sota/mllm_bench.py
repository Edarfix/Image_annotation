"""MLLM-alone detection benchmark on the dev datasets (CPU, login node).

1. Converts the Claude sub-agents' answers (cache/sota/claude_detect/answers_<model>.jsonl, pixel
   boxes on images resized to 1280 px at most) into ``propose.py``'s format under
   ``cache/sota/proposals/mllm_<model>/``.
2. Scores every ``mllm_*`` prediction folder (and the detector baselines) on the same images:
   the first 50 valid images of each dev dataset ("dev50") and, as the Claude runs only cover
   it, the first 50 of apoce ("apoce50"). Prints a markdown table and writes
   research/rf100vl_sota/results/mllm_bench_dev.json.

Usage: uv run python scripts/sota/mllm_bench.py [--tags q3vl30,q36,...]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from evaluate import group, read_predictions, score_dataset
from mllm_detect import parse, to_boxes

ROOT = Path(__file__).resolve().parents[2]
P = ROOT / "cache/sota/proposals"
CD = ROOT / "cache/sota/claude_detect"
APOCE = "apoce-aerial-photographs-for-object-detection-of-construction-equipment"


def convert_claude() -> list[str]:
    task = json.loads((CD / "task.json").read_text())
    mapping = json.loads((CD / "mapping.json").read_text())
    sent = {Path(it["file"]).name: (it["width"], it["height"]) for it in task["images"]}
    tags = []
    for f in sorted(CD.glob("answers_*.jsonl")):
        model = f.stem.split("_", 1)[1]
        recs = {}
        for line in f.read_text().splitlines():
            if not line.strip():
                continue
            a = json.loads(line)
            name = a["file"]
            items = a["boxes"] if isinstance(a["boxes"], list) else parse(json.dumps(a["boxes"]))
            b, s, lab = to_boxes(
                items, task["categories"], "pixel", sent[name], tuple(mapping["orig_size"][name])
            )
            iid = mapping["files"][name]
            recs[iid] = {"image_id": iid, "boxes": b, "scores": s, "labels": lab}
        dest = P / f"mllm_{model}" / mapping["dataset"] / "valid.jsonl"
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text("".join(json.dumps(r) + "\n" for r in recs.values()))
        tags.append(model)
        print(f"{model}: {len(recs)} images converted")
    return tags


def first_ids(dataset: str, n: int) -> set[str]:
    from ovannot.paths import data_root

    coco = json.loads(
        (data_root() / "rf100vl" / dataset / "valid/_annotations.coco.json").read_text()
    )
    return {f"valid/{im['id']}" for im in coco["images"][:n]}


def score(folder: Path, datasets: list[str], n: int) -> float | None:
    vals = []
    for d in datasets:
        f = folder / d / "valid.jsonl"
        if not f.exists():
            return None
        keep = first_ids(d, n)
        preds = {k: v for k, v in read_predictions(f).items() if k in keep}
        if len(preds) < len(keep):
            return None
        vals.append(score_dataset(d, "valid", preds, only_predicted=True)["mAP"])
    return 100 * sum(vals) / len(vals)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--tags", default="", help="mllm tags (default: every mllm_* folder)")
    args = p.parse_args()
    convert_claude()
    tags = (
        args.tags.split(",")
        if args.tags
        else sorted(d.name[5:] for d in P.glob("mllm_*") if not d.name.startswith("mllm_calib"))
    )
    rows = {}
    for name, folder in [
        ("SAM 3 (baseline)", P / "sam3"),
        ("MM-GDINO-L (baseline)", P / "mmgdino_l"),
    ] + [(t, P / f"mllm_{t}") for t in tags]:
        rows[name] = {
            "dev50": score(folder, group("dev"), 50),
            "apoce50": score(folder, [APOCE], 50),
        }
    fmt = lambda v: "—" if v is None else f"{v:.2f}"  # noqa: E731
    print("| Model | dev50 mAP (5 datasets x 50 images) | apoce50 mAP |\n|---|---:|---:|")
    for k, v in rows.items():
        print(f"| {k} | {fmt(v['dev50'])} | {fmt(v['apoce50'])} |")
    (ROOT / "research/rf100vl_sota/results/mllm_bench_dev.json").write_text(
        json.dumps(rows, indent=1)
    )


if __name__ == "__main__":
    main()
