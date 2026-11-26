"""Helpers for the RF100-VL SOTA report notebook (built by ``make_report.py``).

Read-only: every number shown comes from ``research/rf100vl_sota/results/*.json`` (written by
``evaluate.py``) or from the cached predictions; nothing here computes a reported mAP.
"""

from __future__ import annotations

import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
from evaluate import domains, group, read_predictions
from IPython.display import Markdown, display
from PIL import Image, ImageOps

from ovannot.paths import data_root

ROOT = Path(__file__).resolve().parents[2]
SOTA = ROOT / "research/rf100vl_sota"
RES = SOTA / "results"
CACHE = ROOT / "cache/sota"
DATA = data_root() / "rf100vl"
DOMAIN_ORDER = ["Aerial", "Document", "Flora/Fauna", "Industrial", "Lab Imaging", "Misc", "Sport"]

# Published references on the RF100-VL test split (sources in literature.md).
PUBLISHED = [
    ("zero-shot", "MM-Grounding-DINO-L (RF100-VL paper)", 15.7),
    ("zero-shot", "SAM 3 (SAM 3 paper)", 15.2),
    ("zero-shot", "Gemini 2.5 Pro (Roboflow blog)", 13.3),
    ("few-shot", "FT-FSOD, fine-tuned MM-GDINO-L (arXiv 2603.28182)", 41.9),
    ("few-shot", "SAM 3 fine-tuned (FT-FSOD Tab. 3)", 36.5),
]

# Our pipelines: (setting, flavour, label, test result, dev result, prediction dir for examples)
PIPELINES = [
    (
        "zero-shot",
        "baseline",
        "SAM 3 (reproduction)",
        "zs_sam3_all_test",
        "zs_sam3_dev_valid",
        "proposals/sam3",
    ),
    (
        "zero-shot",
        "baseline",
        "MM-GDINO-L (reproduction)",
        "zs_mmgdino_l_all_test",
        "zs_mmgdino_l_dev_valid",
        "proposals/mmgdino_l",
    ),
    (
        "zero-shot",
        "baseline",
        "MM-GDINO-B",
        "zs_mmgdino_b_all_test",
        "zs_mmgdino_b_dev_valid",
        "proposals/mmgdino_b",
    ),
    (
        "zero-shot",
        "efficient",
        "eff3 fusion (no verifier)",
        "zs_eff3_all_test",
        "zs_eff3_dev_valid",
        "fused/eff3",
    ),
    (
        "zero-shot",
        "efficient",
        "eff3 + Qwen3.5-9B verifier",
        "zs_eff_q9_all_test",
        "zs_eff_q9_dev_valid",
        "fused/eff3_q9",
    ),
    (
        "zero-shot",
        "top",
        "five fusion (no verifier)",
        "zs_five_all_test",
        "fz_five_dev_valid",
        "fused/five",
    ),
    (
        "zero-shot",
        "top",
        "five + Qwen3.5-122B verifier",
        "zs_top_q122_all_test",
        "zs_top_q122_dev_valid",
        "fused/five_q122",
    ),
    (
        "few-shot",
        "efficient",
        "fine-tuned MM-GDINO-B",
        "fs_ft_b_v2_all_test",
        "ft_mmgdino_b_v2_dev_valid_odd",
        "proposals/ft_mmgdino_b_v2",
    ),
    (
        "few-shot",
        "efficient",
        "ft-B + eff3 fusion",
        "fs_eff_all_test",
        "fs_b_eff3_4_dev_valid_odd",
        "fused/fs_eff",
    ),
    (
        "few-shot",
        "top",
        "fine-tuned MM-GDINO-L",
        "fs_ft_l_v2_all_test",
        "ft_mmgdino_l_v2_dev_valid_odd",
        "proposals/ft_mmgdino_l_v2",
    ),
    (
        "few-shot",
        "top",
        "ft-B + ft-L + five fusion + verifier",
        "fs_top_all_test",
        "fs_top_dev_valid_odd",
        "fused/fs_top",
    ),
]


def load_result(name: str | None) -> dict | None:
    f = RES / f"{name}.json"
    return json.loads(f.read_text()) if name and f.exists() else None


def fmt(x: float | None) -> str:
    return "pending" if x is None else f"{x:.2f}"


def md(text: str) -> None:
    display(Markdown(text))


# ---------------------------------------------------------------------------- the task


def coco(dataset: str, split: str) -> dict:
    return json.loads((DATA / dataset / split / "_annotations.coco.json").read_text())


def dataset_overview() -> None:
    dom = domains()
    rows = defaultdict(lambda: Counter())
    for d in group("all"):
        r = rows[dom[d]]
        r["datasets"] += 1
        for split in ("train", "valid", "test"):
            c = coco(d, split)
            r[f"{split}_images"] += len(c["images"])
            r[f"{split}_boxes"] += len(c["annotations"])
        r["classes"] += len(c["categories"])
    lines = [
        "| domain | datasets | classes | train (10-shot) images / boxes | valid images | "
        "test images / boxes |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    tot = Counter()
    for k in DOMAIN_ORDER:
        r = rows[k]
        tot.update(r)
        lines.append(
            f"| {k} | {r['datasets']} | {r['classes']} | {r['train_images']} / "
            f"{r['train_boxes']} | {r['valid_images']} | {r['test_images']} / "
            f"{r['test_boxes']} |"
        )
    lines.append(
        f"| **all** | {tot['datasets']} | {tot['classes']} | {tot['train_images']} / "
        f"{tot['train_boxes']} | {tot['valid_images']} | {tot['test_images']} / "
        f"{tot['test_boxes']} |"
    )
    md("\n".join(lines))


def load_image(dataset: str, split: str, file_name: str) -> Image.Image:
    with Image.open(DATA / dataset / split / "images" / file_name) as im:
        return ImageOps.exif_transpose(im).convert("RGB")


def draw(ax, image, boxes, labels, names, color="lime", scores=None) -> None:
    ax.imshow(image)
    for i, ((x0, y0, x1, y1), lab) in enumerate(zip(boxes, labels)):
        ax.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, color=color, lw=1.5))
        txt = names[lab] + ("" if scores is None else f" {scores[i]:.2f}")
        ax.text(
            x0,
            y0,
            txt,
            color="black",
            fontsize=6,
            va="bottom",
            bbox=dict(facecolor=color, alpha=0.7, pad=0.5, lw=0),
        )
    ax.axis("off")


def gt(dataset: str, split: str, image: dict, c: dict):
    cats = [k["id"] for k in sorted(c["categories"], key=lambda k: k["id"])]
    idx = {k: i for i, k in enumerate(cats)}
    anns = [a for a in c["annotations"] if a["image_id"] == image["id"]]
    boxes = [
        [a["bbox"][0], a["bbox"][1], a["bbox"][0] + a["bbox"][2], a["bbox"][1] + a["bbox"][3]]
        for a in anns
    ]
    names = [k["name"] for k in sorted(c["categories"], key=lambda k: k["id"])]
    return boxes, [idx[a["category_id"]] for a in anns], names


def show_domain_examples(seed: int = 0) -> None:
    """One test image per domain with its ground truth."""
    rng = random.Random(seed)
    dom = domains()
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    for ax, k in zip(axes.flat, DOMAIN_ORDER):
        d = rng.choice(sorted(x for x in group("all") if dom[x] == k))
        c = coco(d, "test")
        im = rng.choice(
            [i for i in c["images"] if any(a["image_id"] == i["id"] for a in c["annotations"])]
        )
        boxes, labels, names = gt(d, "test", im, c)
        draw(ax, load_image(d, "test", im["file_name"]), boxes, labels, names)
        ax.set_title(f"{k}: {d[:28]}\n{len(names)} classes", fontsize=9)
    axes.flat[-1].axis("off")
    plt.tight_layout()
    plt.show()


def show_few_shot_set(dataset: str, n: int = 8) -> None:
    """The few-shot setting's training data: the official 10-shot train split."""
    c = coco(dataset, "train")
    fig, axes = plt.subplots(1, n, figsize=(2.6 * n, 3))
    for ax, im in zip(axes, c["images"][:n]):
        boxes, labels, names = gt(dataset, "train", im, c)
        draw(ax, load_image(dataset, "train", im["file_name"]), boxes, labels, names)
    plt.suptitle(
        f"{dataset}: train split = {len(c['images'])} images, "
        f"{len(c['annotations'])} boxes, {len(c['categories'])} classes",
        fontsize=10,
    )
    plt.tight_layout()
    plt.show()


# ---------------------------------------------------------------------------- results


def results_table() -> None:
    lines = [
        "| setting | flavour | pipeline | test mAP (100) | held-out 95 | dev mAP |",
        "|---|---|---|---:|---:|---:|",
    ]
    for setting, flavour, label, test, dev, _ in PIPELINES:
        t, v = load_result(test), load_result(dev)
        lines.append(
            f"| {setting} | {flavour} | {label} | "
            f"{fmt(t and t['summary']['mAP'])} | {fmt(t and t['summary']['mAP_heldout'])} | "
            f"{fmt(v and v['summary']['mAP'])} |"
        )
    for setting, label, m in PUBLISHED:
        lines.append(f"| {setting} | published | {label} | {m:.1f} | | |")
    md(
        "\n".join(lines)
        + "\n\nDev = valid split of the 5 dev datasets (few-shot rows: odd-id half, "
        "not used for checkpoint selection). `pending` = not run yet."
    )


def plot_per_domain(names: list[str], labels: list[str]) -> None:
    res = [(lab, load_result(n)) for n, lab in zip(names, labels)]
    res = [(lab, r) for lab, r in res if r]
    if not res:
        md("_No test results yet._")
        return
    w = 0.8 / len(res)
    fig, ax = plt.subplots(figsize=(12, 4))
    for i, (lab, r) in enumerate(res):
        vals = [r["summary"]["per_domain"].get(k, 0) for k in DOMAIN_ORDER]
        ax.bar([x + i * w for x in range(len(DOMAIN_ORDER))], vals, w, label=lab)
    ax.set_xticks([x + w * (len(res) - 1) / 2 for x in range(len(DOMAIN_ORDER))], DOMAIN_ORDER)
    ax.set_ylabel("test mAP")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    plt.show()


def plot_ladder(steps: list[tuple[str, str]], title: str) -> None:
    """Bar chart of an ablation ladder: [(label, result name)]."""
    vals = [(lab, load_result(n)) for lab, n in steps]
    vals = [(lab, r["summary"]["mAP"]) for lab, r in vals if r]
    fig, ax = plt.subplots(figsize=(10, 0.45 * len(vals) + 1))
    ax.barh([v[0] for v in vals][::-1], [v[1] for v in vals][::-1], color="tab:blue")
    for i, (_, m) in enumerate(vals[::-1]):
        ax.text(m + 0.2, i, f"{m:.2f}", va="center", fontsize=8)
    ax.set_xlabel("mAP")
    ax.set_title(title, fontsize=10)
    plt.tight_layout()
    plt.show()


def plot_per_dataset(a: str, b: str, la: str, lb: str) -> None:
    ra, rb = load_result(a), load_result(b)
    if not (ra and rb):
        md(f"_Pending: {a if not ra else b}._")
        return
    dom = domains()
    common = sorted(set(ra["per_dataset"]) & set(rb["per_dataset"]))
    fig, ax = plt.subplots(figsize=(6, 6))
    for k in DOMAIN_ORDER:
        ds = [d for d in common if dom[d] == k]
        ax.scatter(
            [100 * ra["per_dataset"][d]["mAP"] for d in ds],
            [100 * rb["per_dataset"][d]["mAP"] for d in ds],
            s=14,
            label=k,
        )
    ax.plot([0, 100], [0, 100], "k--", lw=0.8)
    ax.set_xlabel(f"{la} (test mAP)")
    ax.set_ylabel(f"{lb} (test mAP)")
    ax.legend(fontsize=7)
    plt.show()
    gains = sorted(common, key=lambda d: rb["per_dataset"][d]["mAP"] - ra["per_dataset"][d]["mAP"])
    md(
        "Largest losses: "
        + ", ".join(
            f"{d} ({100 * (rb['per_dataset'][d]['mAP'] - ra['per_dataset'][d]['mAP']):+.1f})"
            for d in gains[:3]
        )
        + "  \nLargest gains: "
        + ", ".join(
            f"{d} ({100 * (rb['per_dataset'][d]['mAP'] - ra['per_dataset'][d]['mAP']):+.1f})"
            for d in gains[-3:][::-1]
        )
    )


def worst_datasets(name: str, n: int = 8) -> None:
    r = load_result(name)
    if not r:
        md(f"_Pending: {name}._")
        return
    dom = domains()
    rows = sorted(r["per_dataset"].items(), key=lambda kv: kv[1]["mAP"])[:n]
    names = {
        d: [c["name"] for c in sorted(coco(d, "test")["categories"], key=lambda c: c["id"])]
        for d, _ in rows
    }
    md(
        "| dataset | domain | test mAP | class names (first 6) |\n|---|---|---:|---|\n"
        + "\n".join(
            f"| {d} | {dom[d]} | {100 * m['mAP']:.1f} | {', '.join(names[d][:6])} |"
            for d, m in rows
        )
    )


# ---------------------------------------------------------------------------- qualitative


def show_predictions(
    dataset: str,
    preds: list[tuple[str, str]],
    split: str = "test",
    n_images: int = 2,
    min_score: float = 0.3,
    seed: int = 0,
) -> None:
    """Ground truth next to each pipeline's boxes (score >= min_score)."""
    c = coco(dataset, split)
    rng = random.Random(seed)
    ims = rng.sample(
        [i for i in c["images"] if any(a["image_id"] == i["id"] for a in c["annotations"])],
        n_images,
    )
    loaded = [
        (lab, read_predictions(CACHE / p / dataset / f"{split}.jsonl"))
        for lab, p in preds
        if (CACHE / p / dataset / f"{split}.jsonl").exists()
    ]
    fig, axes = plt.subplots(
        n_images, 1 + len(loaded), figsize=(4 * (1 + len(loaded)), 4 * n_images), squeeze=False
    )
    for row, im in zip(axes, ims):
        image = load_image(dataset, split, im["file_name"])
        boxes, labels, names = gt(dataset, split, im, c)
        draw(row[0], image, boxes, labels, names)
        row[0].set_title("ground truth", fontsize=9)
        for ax, (lab, p) in zip(row[1:], loaded):
            rec = p.get(f"{split}/{im['id']}", {"boxes": [], "scores": [], "labels": []})
            keep = [i for i, s in enumerate(rec["scores"]) if s >= min_score]
            draw(
                ax,
                image,
                [rec["boxes"][i] for i in keep],
                [rec["labels"][i] for i in keep],
                names,
                color="orange",
                scores=[rec["scores"][i] for i in keep],
            )
            ax.set_title(lab, fontsize=9)
    plt.suptitle(f"{dataset} ({split})", fontsize=10)
    plt.tight_layout()
    plt.show()


def show_name_expansion(datasets: list[str]) -> None:
    nx = json.loads((SOTA / "name_expansions/mistral-large-4.json").read_text())
    lines = [
        "| dataset | class name | LLM phrases (zero-shot: from the name only) |",
        "|---|---|---|",
    ]
    for d in datasets:
        for phrases in nx[d][:3]:
            lines.append(f"| {d} | {phrases[0]} | {'; '.join(phrases[1:])} |")
    md("\n".join(lines))


def show_verifier_examples(
    dataset: str, pred: str, verify: str, split: str = "valid", n: int = 6, seed: int = 0
) -> None:
    """Crops the verifier saw (red box) with the detector score s and the MLLM's P(yes)."""
    import base64
    import importlib.util
    import io
    import sys
    import types

    if importlib.util.find_spec("openai") is None:  # verify.py needs it only for its client
        sys.modules["openai"] = types.SimpleNamespace(AsyncOpenAI=None)
    from verify import crop_with_box

    pf, vf = CACHE / pred / dataset / f"{split}.jsonl", CACHE / verify / dataset / f"{split}.jsonl"
    if not (pf.exists() and vf.exists()):
        md(f"_Pending: {vf}_")
        return
    p, v = read_predictions(pf), read_predictions(vf)
    c = coco(dataset, split)
    files = {f"{split}/{i['id']}": i["file_name"] for i in c["images"]}
    names = [k["name"] for k in sorted(c["categories"], key=lambda k: k["id"])]
    rng = random.Random(seed)
    picks = []
    for iid in rng.sample(sorted(v), min(len(v), 40)):
        for j, py in enumerate(v[iid]["p_yes"][:5]):
            picks.append((iid, j, py))
    picks = sorted(picks, key=lambda t: t[2])
    picks = picks[: n // 2] + picks[-(n - n // 2) :]  # most rejected and most accepted
    fig, axes = plt.subplots(1, n, figsize=(2.8 * n, 3.2))
    for ax, (iid, j, py) in zip(axes, picks):
        image = load_image(dataset, split, files[iid])
        b64 = crop_with_box(image, p[iid]["boxes"][j], 0.5, 224)
        ax.imshow(Image.open(io.BytesIO(base64.b64decode(b64))))
        ax.set_title(
            f"{names[p[iid]['labels'][j]][:18]}\ns {p[iid]['scores'][j]:.2f}  P(yes) {py:.2f}",
            fontsize=8,
        )
        ax.axis("off")
    plt.tight_layout()
    plt.show()


def budget() -> None:
    usage = [
        json.loads(x) for x in (SOTA / "api_usage.jsonl").read_text().splitlines() if x.strip()
    ]
    pin = sum(u.get("prompt_tokens", 0) for u in usage)
    pout = sum(u.get("completion_tokens", 0) for u in usage)
    md(
        f"Mistral API: {len(usage)} calls, {pin:,} prompt + {pout:,} completion tokens "
        f"(≈ ${(pin * 1.36 + pout * 4.18) / 1e6:.2f} at the $1.36/$4.18 per M list price).  \n"
        "GPU-hours: see README.md (`gpu_hours.sh`, from sacct)."
    )
