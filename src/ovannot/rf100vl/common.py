"""Shared paths, dataset helpers and the prediction-cache format of the RF100-VL pipelines.

Every module of ``ovannot.rf100vl`` reads and writes the same cache format: one JSON line per
image in ``<dir>/<dataset>/<split>.jsonl``::

    {"image_id": "test/42", "boxes": [[x0, y0, x1, y1], ...], "scores": [...], "labels": [...]}

Boxes are absolute pixels of the original image (EXIF-transposed), labels index the dataset's
categories sorted by id. Directories are relative to ``CACHE`` (``cache/rf100vl``), e.g.
``proposals/sam3`` (one detector or MLLM) or ``fused/five`` (a fusion).

This module imports only the standard library at import time: the GPU workers import it inside
the vLLM container, where the repository is put on ``PYTHONPATH`` but not installed.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from ovannot.paths import repo_root

ROOT = repo_root()
DATA = Path(os.environ.get("OVANNOT_DATA", ROOT / "data"))
CACHE = Path(os.environ.get("OVANNOT_RF100VL_CACHE", ROOT / "cache" / "rf100vl"))
CONFIG = ROOT / "configs" / "rf100vl"
LISTS = CONFIG / "lists"
METRICS = ROOT / "results" / "metrics"
USAGE = ROOT / "results" / "usage"
LOGS = ROOT / "logs"
WORKING_DIR = ROOT.parent  # shared caches ($WORKING_DIR/.cache), never inside the repository


def claude_binary() -> str:
    """CLAUDE_CODE_EXECPATH, else the newest Claude Code native binary of the VS Code extension."""
    if os.environ.get("CLAUDE_CODE_EXECPATH"):
        return os.environ["CLAUDE_CODE_EXECPATH"]
    found = sorted(
        (WORKING_DIR / ".vscode-server/extensions").glob(
            "anthropic.claude-code-*/resources/native-binary/claude"
        ),
        key=lambda q: [int(x) for x in q.parts[-4].split("-")[2].split(".")],
    )
    return str(found[-1]) if found else "claude"


def group(name: str) -> list[str]:
    """Datasets of a group: ``all`` (100) or ``dev`` (the 5 tuning datasets, D3)."""
    import yaml  # lazy: not needed by the GPU workers

    cfg = yaml.safe_load((ROOT / "configs/datasets" / f"rf100vl_{name}.yaml").read_text())
    return cfg["datasets"]


def dataset_list(spec: str) -> list[str]:
    """``a,b,c``, ``@file`` (one dataset per line) or a group name (``all``, ``dev``)."""
    if spec.startswith("@"):
        return [x.strip() for x in Path(spec[1:]).read_text().splitlines() if x.strip()]
    if spec in ("all", "dev"):
        return group(spec)
    return [x for x in spec.split(",") if x]


def domains() -> dict[str, str]:
    return json.loads((ROOT / "datasets/rf100vl/domains.json").read_text())["domains"]


def coco(dataset: str, split: str) -> dict:
    return json.loads((DATA / "rf100vl" / dataset / split / "_annotations.coco.json").read_text())


def categories(dataset: str) -> list[str]:
    """Class names in label order (categories sorted by id; identical across splits)."""
    return [c["name"] for c in sorted(coco(dataset, "test")["categories"], key=lambda c: c["id"])]


def images(dataset: str, split: str) -> list[tuple[str, Path]]:
    """``(image_id, path)`` for every image of a split; ids are ``"<split>/<coco id>"``."""
    root = DATA / "rf100vl" / dataset / split
    return [
        (f"{split}/{im['id']}", root / "images" / im["file_name"])
        for im in coco(dataset, split)["images"]
    ]


def load_rgb(path: Path):
    """The image as RGB, EXIF orientation applied (the orientation the boxes refer to)."""
    from PIL import Image, ImageOps

    with Image.open(path) as im:
        return ImageOps.exif_transpose(im).convert("RGB")


def read_predictions(path: Path) -> dict[str, dict]:
    """One cache file (``<dir>/<dataset>/<split>.jsonl``) as ``{image_id: record}``."""
    out = {}
    for line in Path(path).read_text().splitlines():
        if line.strip():
            rec = json.loads(line)
            out[rec["image_id"]] = rec
    return out


def write_predictions(path: Path, records) -> None:
    """Write records (an iterable of dicts with ``image_id``) as one cache file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in records))


def cache_dir(spec: str | Path) -> Path:
    """``fused/five`` (relative to ``CACHE``), ``cache/rf100vl/fused/five`` (relative to the
    repository) or an absolute path."""
    p = Path(spec)
    if p.is_absolute():
        return p
    return ROOT / p if p.parts[0] == "cache" else CACHE / p
