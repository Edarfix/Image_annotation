"""Sandbox of one builder session: an anonymous copy of a dataset's official 10-shot ``train`` split
plus the starter kit, and the anonymous copy of the held-out images the harness predicts on.

Nothing written here names the dataset: images are renamed ``img_0000.jpg``..., the COCO file keeps
only id / file_name / width / height, the boxes and the categories (ids 0..K-1 in category-id order,
names verbatim); the mirror's ``original_file_name`` (Roboflow hash names), ``hf_image_id`` and
``info`` are dropped. The id -> dataset mapping lives in the harness directory (inside the
repository's git-ignored cache), never in the sandbox.
"""

from __future__ import annotations

import json
import secrets
import shutil
from pathlib import Path

from ovannot.rf100vl import common

KIT = Path(__file__).parent / "kit"
CONF = common.CONFIG / "builder"


def settings() -> dict:
    import yaml

    return yaml.safe_load((CONF / "builder.yaml").read_text())


def wd_path(rel: str) -> Path:
    return common.WORKING_DIR / rel


def copy_image(src: Path, dst_stem: Path) -> Path:
    """Byte copy, unless the image carries an EXIF orientation (then the transposed pixels, PNG), so
    that the copy's pixel grid is the one the labels and the evaluation refer to."""
    from PIL import Image

    with Image.open(src) as im:
        orient = im.getexif().get(274, 1)
    if orient in (None, 1):
        dst = dst_stem.with_suffix(src.suffix.lower())
        shutil.copyfile(src, dst)
        return dst
    dst = dst_stem.with_suffix(".png")
    common.load_rgb(src).save(dst)
    return dst


def anon_coco(dataset: str, split: str, img_dir: Path, prefix: str) -> tuple[dict, dict]:
    """Copy a split's images under anonymous names; return the anonymised COCO dict and the
    {anonymous file name: "<split>/<coco id>"} map (kept by the harness only)."""
    c = common.coco(dataset, split)
    cats = sorted(c["categories"], key=lambda x: x["id"])
    cidx = {x["id"]: k for k, x in enumerate(cats)}
    src_root = common.DATA / "rf100vl" / dataset / split / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    images, idmap, mapping = [], {}, {}
    for k, im in enumerate(sorted(c["images"], key=lambda i: i["id"])):
        dst = copy_image(src_root / im["file_name"], img_dir / f"{prefix}_{k:05d}")
        images.append(
            {"id": k, "file_name": dst.name, "width": im["width"], "height": im["height"]}
        )
        idmap[im["id"]] = k
        mapping[dst.name] = f"{split}/{im['id']}"
    anns = [
        {
            "id": n,
            "image_id": idmap[a["image_id"]],
            "category_id": cidx[a["category_id"]],
            "bbox": [round(float(v), 2) for v in a["bbox"]],
            "area": round(float(a["bbox"][2]) * float(a["bbox"][3]), 2),
            "iscrowd": 0,
        }
        for n, a in enumerate(c["annotations"])
    ]
    out = {
        "images": images,
        "annotations": anns,
        "categories": [{"id": k, "name": x["name"]} for k, x in enumerate(cats)],
    }
    return out, mapping


def make_sandbox(dataset: str, harness: Path, cfg: dict, caps_text: dict) -> dict:
    """Create the sandbox and return the session record (also written to harness/session.json)."""
    sid = secrets.token_hex(4)
    sb = wd_path(cfg["container"]["sandbox_root"]) / sid
    (sb / "data/train").mkdir(parents=True)
    coco, train_map = anon_coco(dataset, "train", sb / "data/train/images", "img")
    (sb / "data/train/annotations.json").write_text(json.dumps(coco))
    names = [x["name"] for x in coco["categories"]]
    (sb / "data/classes.json").write_text(json.dumps(names, ensure_ascii=False))
    for sub in ("pipeline", "work", "logs", "downloads", ".tmp", ".home", ".venv"):
        (sb / sub).mkdir()
    shutil.copytree(KIT / "tools", sb / "tools")
    shutil.copyfile(KIT / "predict_stub.sh", sb / "pipeline/predict.sh")
    (sb / "pipeline/predict.sh").chmod(0o755)
    n_boxes = len(coco["annotations"])
    task = (
        (CONF / "TASK.md")
        .read_text()
        .format(
            sandbox=sb,
            n_images=len(coco["images"]),
            n_boxes=n_boxes,
            n_classes=len(names),
            classes=json.dumps(names, ensure_ascii=False),
            hf_cache=wd_path(cfg["container"]["hf_cache"]),
            seed_models="\n".join(f"  - {m}" for m in cfg["seed_models"]),
            **caps_text,
        )
    )
    (sb / "TASK.md").write_text(task)
    harness.mkdir(parents=True, exist_ok=True)
    (harness / "train_map.json").write_text(json.dumps(train_map))
    sess = {"sid": sid, "dataset": dataset, "sandbox": str(sb), "n_train_images": len(coco["images"]),
            "n_train_boxes": n_boxes, "n_classes": len(names)}  # fmt: skip
    (harness / "session.json").write_text(json.dumps(sess, indent=1))
    return sess


def make_eval_dir(dataset: str, split: str, sid: str, harness: Path, cfg: dict) -> Path:
    """Held-out images under anonymous names, outside the sandbox (only the predict step binds it)."""
    root = wd_path(cfg["container"]["eval_root"]) / sid
    if root.exists():
        shutil.rmtree(root)
    _, mapping = anon_coco(dataset, split, root / "images", "eval")
    (root / "out").mkdir(parents=True)
    (harness / f"eval_map_{split}.json").write_text(json.dumps(mapping))
    return root
