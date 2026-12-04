"""Shared loading and plotting code for the RF100-VL result notebooks (CPU only).

Reads only cached predictions and results JSONs; never calls a model.

- Predictions: ``cache/rf100vl/<path>/<dataset>/<split>.jsonl``, one record per image
  ``{"image_id", "boxes" (xyxy pixels), "scores", "labels" (index into categories sorted by id)}``.
- Ground truth and images: ``data/rf100vl/<dataset>/<split>/_annotations.coco.json`` and ``images/``.
- Results: ``results/metrics/<name>.json`` (``ovannot.rf100vl.evaluate``).

Colours in every image figure: ground truth green; predictions blue when they match a
ground-truth box of the same class at IoU >= 0.5 (true positive), purple when that ground-truth box
was already taken by a higher-scored box (duplicate), orange when they overlap a ground-truth box of
another class at IoU >= 0.5 (wrong class), red otherwise (false positive).
"""

from __future__ import annotations

import json
import textwrap
from functools import lru_cache
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from IPython.display import Markdown, display
from PIL import Image, ImageOps

from ovannot.rf100vl import common

ROOT = common.ROOT
RES = common.METRICS
CACHE = common.CACHE
DATA = common.DATA / "rf100vl"
DOMAINS = json.loads((ROOT / "configs/rf100vl/domains.json").read_text())["domains"]
DOMAIN_ORDER = ["Aerial", "Document", "Flora/Fauna", "Industrial", "Lab Imaging", "Misc", "Sport"]
DOMAIN_COLOR = dict(
    zip(
        DOMAIN_ORDER,
        ["#4c78a8", "#f58518", "#54a24b", "#b279a2", "#e45756", "#9d755d", "#72b7b2"],
        strict=False,
    )
)
C_GT, C_TP, C_CLS, C_FP, C_DUP = "#00e000", "#1f8fff", "#ff9900", "#ff2020", "#b040ff"

# Short label -> prediction folder under cache/rf100vl. "rescore:" entries are computed on the fly.
PIPES = {
    # detectors and fusions (full test)
    "SAM 3": "proposals/sam3",
    "MM-GDINO-L": "proposals/mmgdino_l",
    "MM-GDINO-B": "proposals/mmgdino_b",
    "sam3_mx": "fused/sam3_mx_self",
    "eff3": "fused/eff3",
    "five": "fused/five",
    # MLLM alone (mt5 for the API / subscription models, full test for Qwen 122B / 9B)
    "Sonnet": "proposals/mllm_B_sonnet",
    "Opus": "proposals/mllm_B_opus",
    "GPT-5.6": "proposals/mllm_B_gpt",
    "GLM 5.3f": "proposals/mllm_B_glmf",
    "Mistral L4": "proposals/mllm_B_ml4",
    "Qwen3-VL-30B": "proposals/mllm_B_q3vl30",
    "Qwen 122B": "proposals/mllm_q122",
    "Qwen 9B": "proposals/mllm_q9",
    # five + MLLM boxes (WBF), at the W chosen on dev
    "five+Sonnet": "fused/B_five_B_sonnet_w5",
    "five+Opus": "fused/B_five_B_opus_w5",
    "five+GPT": "fused/B_five_B_gpt_w1",
    "five+GLM": "fused/B_five_B_glmf_w1",
    "five+Mistral": "fused/B_five_B_ml4_w1",
    "five+Qwen122B": "fused/five_mllmq122",
    "eff3+Qwen9B": "fused/eff3_mllmq9",
    # round 2 (workstream B): prompt v2 (class names as a JSON list), effort low, lenient parse
    "Sonnet v2": "proposals/mllm_B2_sonnet_v2",  # mt5
    "ML4 v2": "proposals/mllm_B2_ml4_v2low",  # full test
    "GLM v2": "proposals/mllm_B2_glm_v2",  # full test
    "five+ML4v2": "fused/five_mllmml4v2",  # five:5 + ML4 v2:1
    "five+Q122+ML4v2": "fused/five_q122_ml4v2",  # five:5 + Qwen122:1 + ML4 v2:1
    "4-source best": "fused/five_q122_ml4v2_glmv2",  # five:5 + Qwen122:1 + ML4 v2:1 + GLM v2:1
    "five+Sonv2+ML4": "fused/B2mt_five_son2v_ml4",  # five:5 + Sonnet v2:5 + ML4 v2:1 (mt5)
    # crop verifier (122B) re-scoring of five (p10_fusion:five_judged)
    "five+verifier": "rescore:verify/q122_five_desc:fused/five",  # keeps P(yes) per box
    "five+verifier+Q122": "A/top_q122_mllmq122",
    "top": "A/top_q122_4way",  # five re-scored + Qwen122 + ML4 v2 + GLM v2, 5:1:1:1
    # SAM 3 box tightening of MLLM boxes (p10_fusion sources)
    "Qwen 122B tight": "A/test_mllm_q122",
    "ML4 v2 tight": "A/test_mllm_B2_ml4_v2low",
    "GLM v2 tight": "A/test_mllm_B2_glm_v2",
    # fusion pipeline variants (configs/pipelines/p10_fusion/variants.yaml)
    "all9": "fused/all9",  # nine full-test sources, equal weights (= dev-tuned)
    "all12": "fused/all12",  # + Sonnet, GPT, Qwen3-VL (mt5 images)
    "best (28.21)": "A/five_q122_4way_tight",  # top_tight: judged five + tightened MLLM boxes
    # agents (mini-test subsets)
    "Sonnet C1": "agent_c/c1_sonnet_mt2",
    "Sonnet C2": "agent_c/c2_sonnet_mt2_m0.3_0.1",
    "GPT C1": "agent_c/c1_gpt_mt2",
    "GPT C2": "agent_c/c2_gpt_mt2_m0.3_0.1",
    "Qwen C1t": "agent_c/q36_c1t_mt5",
    "Qwen C2": "agent_c/q36_c2_mt5_m0.3_0.1",
    "Qwen v3 0-shot": "agent_c/v3_q122_s0_test",  # agent test10 (test split)
    "Qwen v3 1-shot": "agent_c/v3_q122_s1_test",  # few_shot
    "Qwen v3 0-shot dev": "agent_c/v3_q122_s0_dev",  # agent dev10 (valid split)
    "Qwen v3 1-shot dev": "agent_c/v3_q122_s1_dev",  # few_shot
    # few-shot (10-shot fine-tuned MM-GDINO, p20-p22)
    "ft-B": "proposals/ft_mmgdino_b_v2",
    "ft-L": "proposals/ft_mmgdino_l_v2",
    "few-shot top": "fused/fs_bl_five",
    # distilled student (p20_finetune; full test)
    "student": "proposals/ft_mmgdino_b_dist5q_t0.3",
    "teacher": "fused/five_mllmq122",
    "pseudo-labels": "thresh:0.3:fused/five_mllmq122",
}


def setup() -> None:
    """JPEG figures (160 dpi: readable in the notebook while keeping it reasonably light)."""
    plt.rcParams.update({"figure.dpi": 160, "savefig.dpi": 160, "font.size": 9})
    try:
        ip = get_ipython()
        ip.run_line_magic("config", "InlineBackend.figure_formats = ['jpeg']")
        ip.run_line_magic(
            "config",
            "InlineBackend.print_figure_kwargs = "
            "{'bbox_inches': 'tight', 'pil_kwargs': {'quality': 70}}",
        )
    except NameError:
        pass


def md(text: str) -> None:
    display(Markdown(textwrap.dedent(text)))


# ----------------------------------------------------------------------------- data


@lru_cache(maxsize=64)
def coco(ds: str, split: str = "test") -> dict:
    c = json.loads((DATA / ds / split / "_annotations.coco.json").read_text())
    c["_by_id"] = {im["id"]: im for im in c["images"]}
    anns: dict[int, list] = {}
    for a in c["annotations"]:
        anns.setdefault(a["image_id"], []).append(a)
    c["_anns"] = anns
    cats = sorted(c["categories"], key=lambda x: x["id"])
    c["_names"] = [x["name"] for x in cats]
    c["_cat_index"] = {x["id"]: i for i, x in enumerate(cats)}
    return c


def names(ds: str, split: str = "test") -> list[str]:
    """Class names in label-index order (categories sorted by id)."""
    return coco(ds, split)["_names"]


def gt(ds: str, iid: str) -> tuple[np.ndarray, np.ndarray]:
    """Ground-truth boxes (xyxy) and label indices of image ``iid`` (e.g. ``"test/42"``)."""
    split, n = iid.split("/")
    c = coco(ds, split)
    anns = c["_anns"].get(int(n), [])
    b = np.array(
        [
            [a["bbox"][0], a["bbox"][1], a["bbox"][0] + a["bbox"][2], a["bbox"][1] + a["bbox"][3]]
            for a in anns
        ]
    ).reshape(-1, 4)
    lab = np.array([c["_cat_index"][a["category_id"]] for a in anns], dtype=int)
    return b, lab


def image(ds: str, iid: str, max_side: int = 640) -> tuple[Image.Image, float]:
    split, n = iid.split("/")
    info = coco(ds, split)["_by_id"][int(n)]
    im = ImageOps.exif_transpose(Image.open(DATA / ds / split / "images" / info["file_name"]))
    im = im.convert("RGB")
    s = min(1.0, max_side / max(im.size))
    if s < 1:
        im = im.resize((round(im.width * s), round(im.height * s)), Image.BILINEAR)
    return im, s


def _read_jsonl(path: Path) -> dict[str, dict]:
    out = {}
    if path.exists():
        for line in path.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                out[r["image_id"]] = r
    return out


@lru_cache(maxsize=256)
def preds(path: str, ds: str, split: str = "test") -> dict[str, dict]:
    """All records of one prediction folder for one dataset ({} when not run)."""
    if path.startswith("rescore:"):
        _, ver, base = path.split(":")
        return rescore(preds(base, ds, split), _read_jsonl(CACHE / ver / ds / f"{split}.jsonl"))
    if path.startswith("thresh:"):  # pseudo-labels: boxes of a teacher with score >= tau
        _, tau, base = path.split(":")
        return {i: _keep(r, float(tau)) for i, r in preds(base, ds, split).items()}
    return _read_jsonl(CACHE / path / ds / f"{split}.jsonl")


def _keep(rec: dict, tau: float) -> dict:
    k = [i for i, x in enumerate(rec["scores"]) if x >= tau]
    return {**rec, **{f: [rec[f][i] for i in k] for f in ("boxes", "scores", "labels")}}


def pred(pipe: str, ds: str, iid: str) -> dict | None:
    """Record of one image for a pipeline label of PIPES (or a raw cache path)."""
    path = PIPES.get(pipe, pipe)
    return preds(path, ds, iid.split("/")[0]).get(iid)


def rescore(base: dict, ver: dict, alpha: float = 0.25, p_rest: float = 0.05) -> dict:
    """Verifier re-scoring, as ovannot.rf100vl.rescore (geo): s^(1-a) * p^a, p = p_rest beyond
    the verified top-K. Only images with verifier answers are returned."""
    out = {}
    for iid, rec in base.items():
        if iid not in ver:
            continue
        ps = ver[iid].get("p_yes", [])
        sc = [
            (s ** (1 - alpha)) * ((ps[i] if i < len(ps) and ps[i] is not None else p_rest) ** alpha)
            for i, s in enumerate(rec["scores"])
        ]
        order = sorted(range(len(sc)), key=lambda i: -sc[i])
        out[iid] = {
            "image_id": iid,
            "boxes": [rec["boxes"][i] for i in order],
            "scores": [sc[i] for i in order],
            "labels": [rec["labels"][i] for i in order],
            "p_yes": [ps[i] if i < len(ps) else None for i in order],
        }
    return out


# ----------------------------------------------------------------------------- matching


def iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a, b = np.asarray(a, float).reshape(-1, 4), np.asarray(b, float).reshape(-1, 4)
    x0 = np.maximum(a[:, None, 0], b[None, :, 0])
    y0 = np.maximum(a[:, None, 1], b[None, :, 1])
    x1 = np.minimum(a[:, None, 2], b[None, :, 2])
    y1 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)
    area = lambda z: (z[:, 2] - z[:, 0]) * (z[:, 3] - z[:, 1])  # noqa: E731
    return inter / np.maximum(area(a)[:, None] + area(b)[None, :] - inter, 1e-9)


def top(rec: dict | None, n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not rec or not rec["boxes"]:
        return np.zeros((0, 4)), np.zeros(0), np.zeros(0, int)
    s = np.asarray(rec["scores"], float)
    o = np.argsort(-s, kind="stable")[:n]
    return np.asarray(rec["boxes"], float)[o], s[o], np.asarray(rec["labels"], int)[o]


def match(boxes, labels, gtb, gtl, thr: float = 0.5, with_iou: bool = False):
    """Greedy COCO-style matching of score-sorted boxes: 'tp', 'dup' (IoU >= thr with a box of
    the same class already matched by a higher-scored box), 'cls' (IoU >= thr with a box of
    another class only) or 'fp' (with ``with_iou``: also the IoU of each true positive). For AP,
    'dup', 'cls' and 'fp' are all false positives."""
    status, used, ious = [], np.zeros(len(gtl), bool), []
    m = iou(boxes, gtb) if len(gtl) and len(boxes) else np.zeros((len(boxes), len(gtl)))
    for i in range(len(boxes)):
        same = np.where((gtl == labels[i]) & ~used, m[i], 0.0)
        j = int(np.argmax(same)) if len(gtl) else -1
        if j >= 0 and same[j] >= thr:
            used[j] = True
            status.append("tp")
            ious.append(float(same[j]))
        elif len(gtl) and np.where(gtl == labels[i], m[i], 0.0).max() >= thr:
            status.append("dup")
        elif len(gtl) and m[i].max() >= thr:
            status.append("cls")
        else:
            status.append("fp")
    return (status, ious) if with_iou else status


# ----------------------------------------------------------------------------- image figures


def _draw(ax, b, color, s, lw=1.6, text=None):
    x0, y0, x1, y1 = (np.asarray(b) * s).tolist()
    ax.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec=color, lw=lw))
    if text:
        ax.text(
            x0,
            y0,
            text,
            color="white",
            fontsize=6,
            va="bottom",
            bbox=dict(fc=color, ec="none", pad=0.5, alpha=0.8),
        )


def n_top(ds: str, iid: str, n: int | str = "gt") -> int:
    """Number of boxes drawn per pipeline: the number of ground-truth boxes (at least 3, at most
    40) by default, i.e. the boxes that matter most for AP."""
    if n == "gt":
        return int(np.clip(len(gt(ds, iid)[1]), 3, 40))
    return int(n)


def short_names(nm: list[str]) -> list[str]:
    """Class names without the words they all share at the start ("Nestle every day dairy
    whitener 400g" -> "…whitener 400g"), so that truncated labels keep what tells them apart."""
    import os

    pre = os.path.commonprefix(nm) if len(nm) > 1 else ""  # noqa: RUF071 (strings, on purpose)
    pre = pre[: pre.rfind(" ") + 1]  # whole words only
    return [("…" + x[len(pre) :]) if len(pre) >= 4 else x for x in nm]


def panel(
    ax,
    ds: str,
    iid: str,
    pipe: str | None = None,
    n: int | str = "gt",
    show_labels: bool = False,
    max_side: int = 480,
    title: str | None = None,
    thr: float = 0.5,
    label_len: int = 12,
) -> None:
    im, s = image(ds, iid, max_side)
    ax.imshow(im)
    ax.set_xticks([]), ax.set_yticks([])
    gtb, gtl = gt(ds, iid)
    nm = short_names(names(ds, iid.split("/")[0]))
    if pipe is None:
        for b, lab in zip(gtb, gtl, strict=False):
            _draw(ax, b, C_GT, s, text=nm[lab][: label_len + 2] if show_labels else None)
        t = f"GT: {len(gtl)} boxes"
    else:
        rec = pred(pipe, ds, iid)
        if rec is None:
            ax.text(
                0.5,
                0.5,
                "not run on\nthis image",
                transform=ax.transAxes,
                ha="center",
                va="center",
                color="white",
                fontsize=11,
                bbox=dict(fc="black", alpha=0.6),
            )
            t = f"{pipe}: -"
        else:
            k = n_top(ds, iid, n)
            b, sc, lab = top(rec, k)
            st, _ious = match(b, lab, gtb, gtl, thr, with_iou=True)
            col = {"tp": C_TP, "cls": C_CLS, "fp": C_FP, "dup": C_DUP}
            for bi, li, si, ss in list(zip(b, lab, sc, st, strict=False))[::-1]:  # best on top
                _draw(
                    ax,
                    bi,
                    col[ss],
                    s,
                    lw=1.4,
                    text=f"{nm[li][:label_len]} {si:.2f}" if show_labels else None,
                )
            ntp = st.count("tp")
            t = f"{pipe}: {ntp}/{len(gtl)} TP in top {k}"
            if thr != 0.5:  # strict colouring: also give the IoU-0.5 count and the mean IoU
                st5, i5 = match(b, lab, gtb, gtl, 0.5, with_iou=True)
                t = f"{pipe}: TP {st5.count('tp')}@.5, {ntp}@{thr:g} / {len(gtl)}" + (
                    f", mIoU {np.mean(i5):.2f}" if i5 else ""
                )
            if st.count("dup"):
                t += f", {st.count('dup')} dup"
            if st.count("cls"):
                t += f", {st.count('cls')} wrong cls"
    ax.set_title(title or t, fontsize=8)


def compare(
    images: list[tuple[str, str]],
    pipes: list[str],
    n: int | str = "gt",
    show_labels: bool = False,
    col_w: float = 2.9,
    max_side: int = 480,
    thr: float = 0.5,
    label_len: int = 12,
    ncols: int | None = None,
) -> None:
    """Rows = images, columns = ground truth + one column per pipeline (with ``ncols``, the
    panels of one image wrap over several rows)."""
    if ncols:
        for ds, iid in images:
            cells = [None, *pipes]
            rows = -(-len(cells) // ncols)
            w, h = image(ds, iid, max_side)[0].size
            aspect = h / w
            fig, axes = plt.subplots(
                rows, ncols, figsize=(col_w * ncols, (col_w * aspect + 0.35) * rows), squeeze=False
            )
            for k, ax in enumerate(axes.flat):
                if k < len(cells):
                    panel(ax, ds, iid, cells[k], n, show_labels, max_side, thr=thr,
                          label_len=label_len)  # fmt: skip
                else:
                    ax.axis("off")
            fig.tight_layout()
            plt.show()
        return
    cols = 1 + len(pipes)
    fig, axes = plt.subplots(
        len(images), cols, figsize=(col_w * cols, col_w * 0.85 * len(images)), squeeze=False
    )
    for r, (ds, iid) in enumerate(images):
        panel(axes[r, 0], ds, iid, None, show_labels=show_labels, max_side=max_side)
        axes[r, 0].set_ylabel(f"{ds[:22]}\n{iid} ({DOMAINS[ds]})", fontsize=7)
        for c, p in enumerate(pipes, 1):
            panel(axes[r, c], ds, iid, p, n, show_labels, max_side, thr=thr, label_len=label_len)
    fig.tight_layout()
    plt.show()


def legend() -> None:
    md(
        f"Colours: <span style='color:{C_GT}'>**ground truth**</span>, "
        f"<span style='color:{C_TP}'>**true positive**</span> (same class, IoU ≥ 0.5), "
        f"<span style='color:{C_DUP}'>**duplicate**</span> (same class, IoU ≥ 0.5 with a "
        "ground-truth box already taken by a higher-scored box), "
        f"<span style='color:{C_CLS}'>**right place, wrong class**</span>, "
        f"<span style='color:{C_FP}'>**false positive**</span> (no ground-truth box at IoU ≥ 0.5). "
        "For AP, duplicates, wrong-class and red boxes are all false positives. Each pipeline shows "
        "its top-N boxes by score, N = number of ground-truth boxes (min 3, max 40)."
    )


def classes(ds: str, k: int = 40) -> None:
    nm = names(ds)
    md(
        f"**{ds}** ({DOMAINS[ds]}), {len(nm)} classes: "
        + ", ".join(f"`{x}`" for x in nm[:k])
        + (" …" if len(nm) > k else "")
    )


# ----------------------------------------------------------------------------- report examples

EXAMPLE_SCORES = ROOT / "results" / "analysis" / "example_scores.json"
EXAMPLE_RESULTS = {  # pipeline label of example_scores.json -> full-test results JSON
    "SAM 3": "zs_sam3_all_test",
    "sam3_mx": "zs_sam3_mx_all_test",
    "five": "zs_five_all_test",
    "top": "zs_top_q122_4way_all_test",
}


def blank(ds: str, iid: str, max_side: int = 1600) -> None:
    """The image alone (EXIF-transposed), at its own resolution up to ``max_side``."""
    import io

    from IPython.display import Image as IImage

    im, s = image(ds, iid, max_side)
    w0, h0 = round(im.width / s), round(im.height / s)
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=88)
    md(
        f"*`{ds}` `{iid}`: {w0} × {h0} px"
        + (f", shown at {im.width} × {im.height}*" if s < 1 else ", full resolution*")
    )
    display(IImage(data=buf.getvalue(), format="jpeg"))


def model_inputs(
    ds: str, iid: str, full: bool = True, names_model: str = "mistral-large-4"
) -> None:
    """Exactly what each pipeline of the examples receives for this image: the class names, their
    LLM expansion and (``full``) the detector queries, the MLLM prompts and the verifier question."""
    from ovannot.rf100vl import mllm

    nm = names(ds)
    exp = json.loads((ROOT / f"configs/rf100vl/names/{names_model}.json").read_text())[ds]
    w, h = image(ds, iid, 10**6)[0].size
    sc = min(1.0, mllm.MAX_SIDE / max(w, h))
    ws, hs = round(w * sc), round(h * sc)
    rows = "\n".join(f"| `{r[0]}` | " + "; ".join(f"`{x}`" for x in r[1:]) + " |" for r in exp)
    plural = "s" if len(nm) > 1 else ""
    md(
        f"""
**What the models are given.** The image ({w} × {h} px) and the {len(nm)} class name{plural} of
the dataset, in this order: `{json.dumps(nm, ensure_ascii=False)}`. Every image of the dataset
comes with all its class names, whether or not the class is in the image. Nothing else: not the
dataset name, not the number of objects, not other images or labels.

LLM rewriting of the names (`{names_model}`, written once per dataset from the list of names only;
`configs/rf100vl/names/{names_model}.json`):

| class name (raw) | phrases written by the LLM |
|---|---|
{rows}
"""
    )
    if not full:
        md(
            "Detector queries, verifier question and MLLM prompts: as in example 1 of §1.3, with "
            f"these names (MLLM image sent at {ws} × {hs} px)."
        )
        return
    caption = ". ".join(n.strip().lower() for n in nm) + "."
    p1 = json.loads((ROOT / "configs/rf100vl/prompts/mllm_detect_v1.json").read_text())
    p2 = json.loads((ROOT / "configs/rf100vl/prompts/mllm_detect_v2.json").read_text())

    def fill(pr: dict, coords: str) -> str:
        return pr["user"].format(
            names=mllm.fmt_names(pr, nm), coords=pr["coords"][coords].format(w=ws, h=hs)
        )

    q = _const("src/ovannot/rf100vl/verify.py", "QUESTION_DESC").format(
        name=nm[0], desc="; ".join(exp[0][1:])
    )
    queries = ", ".join(f"`{x}`" for x in nm[:8]) + (" …" if len(nm) > 8 else "")
    md(
        f"""
- **SAM 3** (raw names): one text query per class name ({queries}); each box keeps the class of its
  query; every box scored ≥ 0.01 is kept, at most 500 per image.
- **five**: the boxes of five detector runs, fused (WBF, §1.2; IoU 0.7, equal weights): SAM 3, MM-GDINO-L
  and MM-GDINO-B on the raw names (MM-GDINO reads all of them in one caption:
  `{caption[:300]}{"…" if len(caption) > 300 else ""}`), plus SAM 3 and MM-GDINO-L queried with
  every entry of the table above, raw name included (a box keeps the class of its row).
- **top**: `five`, re-scored by a crop verifier, then fused (WBF, weights 5:1:1:1) with the
  boxes of three MLLMs that each see the whole image once (sent at {ws} × {hs} px; the exact
  Qwen3.5-122B flags were not recorded, TODO(verify) in `configs/pipelines/p10_fusion/sources.yaml`).
  - Verifier (Qwen3.5-122B), for each of the 30 best boxes of `five`: a crop around the box
    (margin 0.5 × the box size + 16 px) with the box drawn in red, and the question (here for the
    class `{nm[0]}`): *{q}* P(yes) is read from the first answer token; new score
    = score^0.75 · P(yes)^0.25.
  - The three MLLM prompts, verbatim. Qwen3.5-122B (prompt v1, coordinates 0–1000 implicit),
    Mistral Large 4 (prompt v2, coordinates 0–1000 stated), GLM 5.3 flash (prompt v2, pixels):
"""
    )
    show_text(fill(p1, "rel1000"), "Qwen3.5-122B")
    show_text(fill(p2, "rel1000_explicit"), "Mistral Large 4")
    show_text(fill(p2, "pixel"), "GLM 5.3 flash")


FIVE_SOURCES = [  # (label, cache folder, weight) of fused/five (configs/pipelines/p10_fusion/variants.yaml: five)
    ("SAM 3", "proposals/sam3", 1.0),
    ("MM-GDINO-L", "proposals/mmgdino_l", 1.0),
    ("MM-GDINO-B", "proposals/mmgdino_b", 1.0),
    ("SAM 3 + LLM phrases", "fused/sam3_mx_self", 1.0),
    ("MM-GDINO-L + LLM phrases", "fused/mmgdino_l_mx_self", 1.0),
]
SRC_COLORS = ["#1f77b4", "#ff7f0e", "#9467bd", "#17becf", "#e377c2", "#8c564b", "#bcbd22"]


def wbf_demo(
    ds: str,
    iid: str,
    gt_index: int,
    sources: list[tuple[str, str, float]] = FIVE_SOURCES,
    fused: str = "fused/five",
    iou_thr: float = 0.7,
) -> None:
    """Re-run the WBF of ``ovannot.rf100vl.fusion`` on one class of one image, show the cluster of
    source boxes that became the fused box on ground-truth object ``gt_index``, and check that the
    fused box and score are the ones stored in ``fused``."""
    from ovannot.rf100vl import fusion

    gtb, gtl = gt(ds, iid)
    lab = int(gtl[gt_index])
    nm = names(ds)
    weights = np.array([w for _, _, w in sources])
    b, sc, raw, src = [], [], [], []
    for k, (_, path, w) in enumerate(sources):
        rec = preds(path, ds, iid.split("/")[0]).get(iid) or {
            "boxes": [],
            "scores": [],
            "labels": [],
        }
        for bb, ss, ll in zip(rec["boxes"], rec["scores"], rec["labels"], strict=True):
            if ll == lab:
                b.append(bb), sc.append(ss * w), raw.append(ss), src.append(k)
    b, sc, raw, src = np.array(b, float), np.array(sc), np.array(raw), np.array(src)
    fb, fs, members = fusion.wbf(b, sc, src, weights, len(sources), iou_thr, return_members=True)
    io_gt = iou(fb, gtb[gt_index : gt_index + 1])[:, 0]
    ok = np.where(io_gt >= 0.5)[0]
    c = int(ok[np.argmax(fs[ok])]) if len(ok) else int(np.argmax(io_gt))
    m = members[c]
    # check against the stored fusion
    st = pred(fused, ds, iid)
    sb = np.array([x for x, ll in zip(st["boxes"], st["labels"], strict=True) if ll == lab])
    ss = np.array([x for x, ll in zip(st["scores"], st["labels"], strict=True) if ll == lab])
    j = int(np.argmax(iou(fb[c : c + 1], sb)[0])) if len(sb) else -1
    same = j >= 0 and iou(fb[c : c + 1], sb[j : j + 1])[0, 0] > 0.999 and abs(ss[j] - fs[c]) < 1e-4
    rank = int((np.array(st["scores"]) > fs[c] + 1e-4).sum()) + 1  # cache: 5 decimals
    # figure: crop around the cluster and the object
    allb = np.vstack([b[m], fb[c : c + 1], gtb[gt_index : gt_index + 1]])
    im, _ = image(ds, iid, 10**6)
    x0, y0 = allb[:, :2].min(0)
    x1, y1 = allb[:, 2:].max(0)
    pad = 0.25 * max(x1 - x0, y1 - y0) + 10
    x0, y0 = max(0, x0 - pad), max(0, y0 - pad)
    x1, y1 = min(im.width, x1 + pad), min(im.height, y1 + pad)
    crop = im.crop((int(x0), int(y0), int(x1), int(y1)))
    ext = (int(x0), int(x1), int(y1), int(y0))
    ncols = min(3, len(sources) + 1)
    nrows = -(-(len(sources) + 1) // ncols)
    pw = 4.2
    ph = pw * (y1 - y0) / max(x1 - x0, 1) + 0.4
    fig, axes = plt.subplots(nrows, ncols, figsize=(pw * ncols, ph * nrows), squeeze=False)

    def rect(ax, bb, color, lw, ls="-", text=None):
        ax.add_patch(
            plt.Rectangle(
                (bb[0], bb[1]), bb[2] - bb[0], bb[3] - bb[1], fill=False, ec=color, lw=lw, ls=ls
            )
        )
        if text:
            ax.text(bb[0], bb[1], text, color="white", fontsize=7, va="bottom",
                    bbox=dict(fc=color, ec="none", pad=0.5, alpha=0.85))  # fmt: skip

    for k, ax in enumerate(axes.flat):
        ax.set_xticks([]), ax.set_yticks([])
        if k > len(sources):
            ax.axis("off")
            continue
        ax.imshow(crop, extent=ext)
        rect(ax, gtb[gt_index], C_GT, 2.4, "--")
        if k < len(sources):
            mine = sorted([i for i in m if src[i] == k], key=lambda i: raw[i])
            for i in mine:
                rect(ax, b[i], SRC_COLORS[k % len(SRC_COLORS)], 1.6, text=f"{raw[i]:.3f}")
            best = max((raw[i] for i in mine), default=0.0)
            ax.set_title(
                f"{sources[k][0]} (weight {sources[k][2]:g}): {len(mine)} box(es), best {best:.3f}",
                fontsize=8,
            )
        else:
            for i in m:
                rect(ax, b[i], "#bbbbbb", 0.8)
            rect(ax, fb[c], "black", 2.4, text=f"fused {fs[c]:.3f}")
            ax.set_title(
                f"WBF: {len(m)} boxes -> 1 box, IoU {io_gt[c]:.2f} with the GT", fontsize=8
            )
    fig.suptitle(f"{ds} {iid}: one `{nm[lab]}` object (green dashed = ground truth)", fontsize=9)
    fig.tight_layout()
    plt.show()
    # table
    rows = []
    for k, (lbl, _, w) in enumerate(sources):
        mine = [i for i in m if src[i] == k]
        sco = ", ".join(f"{raw[i]:.3f}" for i in sorted(mine, key=lambda i: -raw[i])) or "—"
        best = max((raw[i] for i in mine), default=0.0)
        rows.append(f"| {lbl} | {w:g} | {len(mine)} | {sco} | {best:.3f} |")
    num = " + ".join(
        f"{w:g}×{max((raw[i] for i in m if src[i] == k), default=0.0):.3f}"
        for k, (_, _, w) in enumerate(sources)
    )
    fbox = ", ".join(f"{v:.1f}" for v in fb[c])
    md(
        "| source | weight | boxes in the cluster | their scores | best |\n|---|---:|---:|---|---:|\n"
        + "\n".join(rows)
        + f"\n\nFused score = ({num}) / {weights.sum():g} = **{fs[c]:.3f}**. Fused box "
        f"[{fbox}] = mean of the {len(m)} boxes weighted by their scores; IoU with the "
        f"ground-truth box {io_gt[c]:.2f}. Rank of this box among the {len(st['scores'])} boxes "
        f"of `{fused}` on this image: {rank}. "
        + (
            "Check: this box and score are the ones stored in the cache (recomputed here with "
            "`ovannot.rf100vl.fusion.wbf`)."
            if same
            else "**Check failed**: the recomputed box differs from the stored one."
        )
    )


MLLM_RUNS = [  # (label, cache folder of the run, backend of ovannot.rf100vl.mllm)
    ("Claude Sonnet 5.5", "proposals/mllm_B_sonnet", "claude_cli"),
    ("Claude Sonnet 5.5, prompt v2", "proposals/mllm_B2_sonnet_v2", "claude_cli"),
    ("Claude Opus 5.5", "proposals/mllm_B_opus", "claude_cli"),
    ("GPT-5.6", "proposals/mllm_B_gpt", "codex_cli"),
    ("GLM 5.3 flash", "proposals/mllm_B_glmf", "mistral"),
    ("GLM 5.3 flash, prompt v2", "proposals/mllm_B2_glm_v2", "mistral"),
    ("Mistral Large 4", "proposals/mllm_B_ml4", "mistral"),
    ("Mistral Large 4, prompt v2", "proposals/mllm_B2_ml4_v2low", "mistral"),
    ("Qwen3-VL-30B-A3B", "proposals/mllm_B_q3vl30", "vllm"),
    ("Qwen3.5-122B-A10B", "proposals/mllm_q122", "vllm"),
    ("Qwen3.5-9B", "proposals/mllm_q9", "vllm"),
]


def mllm_runs() -> None:
    """Settings and token use of every MLLM-alone run, read from the files the runs wrote
    (``<split>.meta.json`` per dataset; the effort from the per-image answer-cache key)."""
    lines = [
        "| run | backend | model id | prompt | coords | image sent (long side, max pixels) "
        "| effort | test images | input tokens / image | output tokens / image | truncated "
        "| tool use / sandbox violations |",
        "|---|---|---|---|---|---|---|---:|---:|---:|---:|---|",
    ]
    for label, path, backend in MLLM_RUNS:
        metas = sorted((CACHE / path).glob("*/test.meta.json"))
        if not metas:
            lines.append(f"| {label} | {backend} | (no test run) |" + " |" * 9)
            continue
        ms = [json.loads(f.read_text()) for f in metas]
        n = sum(m.get("images", 0) for m in ms)
        pt = sum(m.get("prompt_tokens", 0) for m in ms)
        ct = sum(m.get("completion_tokens", 0) for m in ms)
        tr = sum(m.get("truncated", 0) for m in ms)
        m0 = ms[0]
        effort = "medium (codex default)" if backend == "codex_cli" else "default"
        bad, audited = 0, 0
        for f in sorted((CACHE / path).glob("*/test.cache.jsonl")):
            for k, line in enumerate(f.read_text().splitlines()):
                if not line.strip():
                    continue
                r = json.loads(line)
                if k == 0 and len(r.get("key", [])) > 5:
                    effort = r["key"][5]
                a = r.get("audit") or {}
                if a:
                    audited += 1
                    bad += bool(a.get("tool_uses") or a.get("violations") or a.get("tools"))
        sz = m0.get("sent_size", {})
        size = f"{sz.get('max_side')}" + (f", {sz['max_pixels']:,}" if sz.get("max_pixels") else "")
        aud = f"{bad} / {audited} audited" if audited else "no tools offered"
        lines.append(
            f"| {label} | `{backend}` | `{m0.get('model')}` | {m0.get('prompt_file', '')[-7:-5]} | "
            f"`{m0.get('coords')}` | {size} | {effort} | {n:,} | {pt / max(n, 1):,.0f} | "
            f"{ct / max(n, 1):,.0f} | {tr} | {aud} |"
        )
    md(
        "\n".join(lines)
        + "\n\nSource: `cache/rf100vl/<run>/<dataset>/test.meta.json` and `test.cache.jsonl` "
        "(written by `ovannot.rf100vl.mllm`). Images counted over the test split (a run on a "
        "mini-test counts its images only; the mt10 GLM run includes mt5). Input tokens include "
        "the image."
    )


def mllm_messages(ds: str, iid: str) -> None:
    """The exact request of each MLLM backend for one image (system prompt, user text)."""
    from ovannot.rf100vl import mllm

    nm = names(ds)
    w, h = image(ds, iid, 10**6)[0].size
    p1 = json.loads((ROOT / "configs/rf100vl/prompts/mllm_detect_v1.json").read_text())
    p2 = json.loads((ROOT / "configs/rf100vl/prompts/mllm_detect_v2.json").read_text())

    def sent(max_side: int, max_pixels: int = 0) -> tuple[int, int]:
        sc = min(1.0, max_side / max(w, h))
        if max_pixels:
            sc = min(sc, (max_pixels / (w * h)) ** 0.5)
        return round(w * sc), round(h * sc)

    def fill(pr: dict, coords: str, size: tuple[int, int]) -> str:
        return pr["user"].format(
            names=mllm.fmt_names(pr, nm),
            coords=pr["coords"][coords].format(w=size[0], h=size[1]),
        )

    cs, ms = sent(1568, 1_150_000), sent(1280)
    md(f"Example image: `{ds}` `{iid}` ({w} × {h} px), classes `{json.dumps(nm)}`.")
    show_text(p1["claude_system"], "Claude (both prompt versions): system prompt")
    show_text(
        fill(p2, "pixel", cs),
        f"Claude, prompt v2: user message = image {cs[0]} × {cs[1]} + this text",
    )
    show_text(
        p1["codex_prefix"] + fill(p1, "pixel", cs),
        f"GPT-5.6 (codex), prompt v1: stdin = this text, image {cs[0]} × {cs[1]} attached with -i "
        "(Codex adds its own built-in agent system prompt, which cannot be removed)",
    )
    show_text(
        fill(p2, "rel1000_explicit", ms),
        f"Mistral Large 4, prompt v2: no system prompt; image {ms[0]} × {ms[1]} + this text",
    )
    show_text(
        fill(p2, "pixel", ms),
        f"GLM 5.3 flash, prompt v2: no system prompt; image {ms[0]} × {ms[1]} + this text",
    )
    show_text(
        fill(p1, "rel1000", ms),
        f"Qwen (vLLM), prompt v1: no system prompt; image {ms[0]} × {ms[1]} + this text",
    )


AGENT_RUNS = [  # (label, run tag under cache/rf100vl/agent_c)
    ("Sonnet C1", "c1_sonnet_mt2"),
    ("Sonnet C2", "c2_sonnet_mt2"),
    ("GPT-5.6 C1", "c1_gpt_mt2"),
    ("GPT-5.6 C2", "c2_gpt_mt2"),
    ("Qwen3.6-35B C1t", "q36_c1t_mt5"),
    ("Qwen3.6-35B C2", "q36_c2_mt5"),
]


def agent_runs(runs: list[tuple[str, str]] | None = None) -> None:
    """Settings of each agent run (``run_args.json``) and what its records show (default: the
    runs of §5.1, ``AGENT_RUNS``)."""
    lines = [
        "| run | harness | model | sampling / effort | max turns | max tool calls | system prompt "
        "| user prompt | candidates given | images | audit ok | submitted | tool calls / image "
        "| most used tools |",
        "|---|---|---|---|---:|---:|---|---|---|---:|---:|---:|---:|---|",
    ]
    for label, tag in runs or AGENT_RUNS:
        d = CACHE / "agent_c" / tag
        a = json.loads((d / "run_args.json").read_text())
        recs = [json.loads(x) for x in (d / "records.jsonl").read_text().splitlines() if x.strip()]
        calls = [
            c.split(".")[-1].replace("mcp__det__", "")
            for r in recs
            for c in r.get("tool_calls", [])
        ]
        cnt: dict[str, int] = {}
        for c in calls:
            cnt[c] = cnt.get(c, 0) + 1
        top_tools = ", ".join(
            f"{k} {v / max(len(recs), 1):.1f}"
            for k, v in sorted(cnt.items(), key=lambda kv: -kv[1])
        )
        harness = {"claude": "Claude Code CLI", "codex": "Codex CLI"}.get(
            a.get("agent"), "open loop (vLLM)"
        )
        prior = f"top {a['prior_k']} of `five`" if a.get("prior") else "none"
        if a.get("agent") == "codex":
            samp = f"reasoning effort {a.get('effort')}"
        elif a.get("agent") == "claude":
            samp = "CLI default"
        else:
            samp = f"temperature {a.get('temperature')}, thinking {'on' if a.get('thinking') else 'off'}"
        lines.append(
            f"| {label} | {harness} | `{a.get('model')}` | {samp} | "
            f"{a.get('max_turns')} | {a.get('max_calls')} | `{Path(a['system']).name}` | "
            f"`{Path(a['user']).name}` | {prior} | {len(recs)} | "
            f"{sum(bool(r.get('audit_ok', True)) for r in recs)} | "
            f"{sum(bool(r.get('submitted')) for r in recs)} | {len(calls) / max(len(recs), 1):.1f} | "
            f"{top_tools} |"
        )
    md(
        "\n".join(lines)
        + "\n\nSource: `cache/rf100vl/agent_c/<run>/run_args.json` and `records.jsonl`. "
        "Prompts in `configs/rf100vl/agent/prompts/`"
        + (
            " (identical to the files the runs read under "
            "`research/rf100vl_sota/agent_c/prompts/`, tag `pre-reorg-2026-11-26`)."
            if runs is None
            else "."
        )
    )


def agent_tools() -> None:
    """The four tools of the agents, as the MCP server lists them (name, description, inputs)."""
    from ovannot.rf100vl.agent.tools import MAX_LISTED, MAX_SIDE, SHOW_THRESHOLD, TOOLS, ZOOM_SIDE

    rows = []
    for t in TOOLS:
        props = t["input_schema"].get("properties", {})
        req = set(t["input_schema"].get("required", []))
        args = "<br>".join(
            f"`{k}`{' (required)' if k in req else ''}: {v.get('description', v.get('type', ''))}"
            for k, v in props.items()
        )
        rows.append(f"| `{t['name']}` | {t['description']} | {args} |")
    md(
        "| tool | description given to the agent (verbatim) | inputs |\n|---|---|---|\n"
        + "\n".join(rows)
        + f"\n\nConstants (`ovannot.rf100vl.agent.tools`): image shown at long side ≤ {MAX_SIDE} px, "
        f"zoom output ≤ {ZOOM_SIDE} px, `detect` lists boxes scored ≥ {SHOW_THRESHOLD}, at most "
        f"{MAX_LISTED} per query."
    )


def _const(rel: str, name: str) -> str:
    """A string constant of a module, read without importing it (verify.py needs openai)."""
    import ast

    for node in ast.walk(ast.parse((ROOT / rel).read_text())):
        if isinstance(node, ast.Assign) and any(
            getattr(t, "id", None) == name for t in node.targets
        ):
            return ast.literal_eval(node.value)
    raise KeyError(f"{name} not in {rel}")


def _fmt(x: float) -> str:
    return f"{x:.1f}"


def image_scores(
    ds: str, iid: str, boxes: bool = True, pipes: tuple[str, ...] = ("SAM 3", "five", "top")
) -> None:
    """Per-image scores of an example image (``results/analysis/example_scores.json``, written by
    ``ovannot.rf100vl.analysis.image_scores``): ground-truth variants, then the pipelines."""
    d = json.loads(EXAMPLE_SCORES.read_text())["images"][f"{ds}/{iid}"]
    d["pipelines"] = {k: d["pipelines"][k] for k in pipes}
    thr = " ".join(f"{t:.2f}"[1:] for t in np.arange(0.5, 0.951, 0.05))
    head = (
        "| predictions scored | mAP@[.50:.95] | AP50 | AP75 | AP at IoU "
        + thr
        + " | AP per class | mAP on the whole dataset |\n|---|---:|---:|---:|---|---|---:|"
    )

    def row(label: str, e: dict, ds_map: str = "") -> str:
        by_t = " ".join(f"{x:.0f}" for x in e["AP_by_iou"])
        by_c = ", ".join(f"{k} {v:.0f}" for k, v in e["AP_by_class"].items())
        return (
            f"| {label} | **{_fmt(e['mAP'])}** | {_fmt(e['AP50'])} | {_fmt(e['AP75'])} | "
            f"{by_t} | {by_c} | {ds_map} |"
        )

    lines = [head]
    for k, e in d["gt_variants"].items():
        lines.append(row(f"*{k}*", e))
    for k, e in d["pipelines"].items():
        if e is None:
            lines.append(f"| {k} | (not run on this image) | | | | | |")
            continue
        dm = per_ds(EXAMPLE_RESULTS[k]).get(ds)
        lines.append(row(f"**{k}** ({e['n_boxes']} boxes)", e, _fmt(dm) if dm is not None else ""))
        if "fragments_merged" in e:
            f = e["fragments_merged"]
            what = "; ".join(
                f"ranks {', '.join(map(str, g['ranks']))} (IoU "
                + ", ".join(f"{x:.2f}" for x in g["iou_each"])
                + f") → union IoU {g['iou_union']:.2f}"
                for g in f["merged"]
            )
            lines.append(row(f"{k}, fragments merged ({what})", f))
    gt = ", ".join(f"{k} × {v}" for k, v in d["gt_counts"].items())
    md(
        f"**Score of this image** (ground truth: {gt}). Source: "
        "`results/analysis/example_scores.json` (`python -m ovannot.rf100vl.analysis.image_scores`, "
        "frozen evaluation on this image alone). Rows in italics score the ground truth itself, "
        "modified, to show what the metric rewards.\n\n" + "\n".join(lines)
    )
    if not boxes:
        return
    parts = []
    for k, e in d["pipelines"].items():
        if not e:
            continue
        t = [
            f"**{k}**, top {d['n_top']} boxes by score\n",
            "| rank | class | score | status | best IoU with a GT box (its class) | "
            "IoU with a GT box of the same class | share of the box inside one GT box |",
            "|---:|---|---:|---|---|---:|---:|",
        ]
        for b in e["top"]:
            t.append(
                f"| {b['rank']} | {b['label']} | {b['score']:.2f} | {b['status']} | "
                f"{b['best_iou']:.2f} ({b['best_iou_class']}) | {b['best_iou_same_class']:.2f} | "
                f"{100 * b['max_inside_gt']:.0f}% |"
            )
        parts.append("\n".join(t))
    md(
        "<details><summary>Top boxes of each pipeline (status at IoU 0.5: tp = true positive, "
        "dup = duplicate, cls = wrong class, fp = false positive)</summary>\n\n"
        + "\n\n".join(parts)
        + "\n\n</details>"
    )


# ----------------------------------------------------------------------------- results JSONs


@lru_cache(maxsize=256)
def res(name: str) -> dict:
    """A results JSON by stem, relative to results/ (e.g. 'zs_five_all_test', 'B/B_sonnet_mt5_all_test')."""
    return json.loads((RES / f"{name}.json").read_text())


def per_ds(name: str, key: str = "mAP") -> dict[str, float]:
    return {d: 100 * v[key] for d, v in res(name)["per_dataset"].items()}


def quantiles(name: str) -> dict:
    v = np.array(list(per_ds(name).values()))
    q = np.percentile(v, [0, 10, 50, 90, 100])
    return dict(zip(["min", "p10", "median", "p90", "max"], q, strict=False)) | {
        "n<1": int((v < 1).sum()),
        "n": len(v),
    }


def table(rows: list[tuple[str, str]], domains: bool = True, dist: bool = True) -> None:
    """Markdown table of results JSONs: mAP, AP50, per-domain mAP and per-dataset quantiles."""
    head = ["Pipeline", "mAP", "AP50"] + (
        ["Aer", "Doc", "Flo", "Ind", "Lab", "Mis", "Spo"] if domains else []
    )
    head += ["median ds", "p10", "p90", "# ds < 1"] if dist else []
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" + "---:|" * (len(head) - 1)]
    for label, name in rows:
        try:
            s = res(name)["summary"]
        except FileNotFoundError:
            lines.append(f"| {label} | (pending: `{name}`) |" + " |" * (len(head) - 2))
            continue
        cells = [label, f"{s['mAP']:.2f}", f"{s['AP50']:.2f}"]
        if domains:
            cells += [f"{s['per_domain'].get(d, float('nan')):.1f}" for d in DOMAIN_ORDER]
        if dist:
            q = quantiles(name)
            cells += [
                f"{q['median']:.1f}",
                f"{q['p10']:.1f}",
                f"{q['p90']:.1f}",
                f"{q['n<1']} / {q['n']}",
            ]
        lines.append("| " + " | ".join(cells) + " |")
    md(
        "\n".join(lines)
        + "\n\nSource: `results/<name>.json` — "
        + ", ".join(f"`{n}`" for _, n in rows)
    )


def domain_bars(rows: list[tuple[str, str]], title: str = "") -> None:
    _fig, ax = plt.subplots(figsize=(10, 3.2))
    w = 0.8 / len(rows)
    x = np.arange(len(DOMAIN_ORDER) + 1)
    for i, (label, name) in enumerate(rows):
        s = res(name)["summary"]
        v = [s["per_domain"].get(d, np.nan) for d in DOMAIN_ORDER] + [s["mAP"]]
        ax.bar(x + i * w - 0.4 + w / 2, v, w, label=label)
    ax.set_xticks(x, [*DOMAIN_ORDER, "mean"])
    ax.set_ylabel("mAP")
    ax.set_title(title)
    ax.legend(fontsize=7, ncol=min(len(rows), 4))
    ax.grid(axis="y", alpha=0.3)
    plt.show()


def dist_curves(rows: list[tuple[str, str]], title: str = "") -> None:
    """Per-dataset mAP sorted from worst to best, one curve per pipeline."""
    _fig, ax = plt.subplots(figsize=(7, 3.2))
    for label, name in rows:
        v = np.sort(list(per_ds(name).values()))
        ax.plot(np.arange(len(v)), v, label=f"{label} (median {np.median(v):.1f})", lw=1.6)
    ax.set_xlabel("datasets, sorted by mAP")
    ax.set_ylabel("mAP")
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
    plt.show()


def scatter(a: str, b: str, la: str, lb: str, annotate: int = 6, title: str = "") -> None:
    """Per-dataset mAP of b against a, coloured by domain; the largest gaps are named."""
    pa, pb = per_ds(a), per_ds(b)
    ks = sorted(set(pa) & set(pb))
    xa, xb = np.array([pa[k] for k in ks]), np.array([pb[k] for k in ks])
    _fig, ax = plt.subplots(figsize=(5, 5))
    for d in DOMAIN_ORDER:
        m = np.array([DOMAINS[k] == d for k in ks])
        ax.scatter(xa[m], xb[m], s=16, c=DOMAIN_COLOR[d], label=d)
    lim = max(xa.max(), xb.max()) + 3
    ax.plot([0, lim], [0, lim], "k--", lw=0.8)
    for i in np.argsort(-np.abs(xb - xa))[:annotate]:
        ax.annotate(ks[i][:20], (xa[i], xb[i]), fontsize=6)
    ax.set_xlabel(f"{la} mAP")
    ax.set_ylabel(f"{lb} mAP")
    wins = int((xb > xa).sum())
    ax.set_title(title or f"{lb} > {la} on {wins} of {len(ks)} datasets", fontsize=9)
    ax.legend(fontsize=6)
    ax.grid(alpha=0.3)
    plt.show()


def delta_bars(a: str, b: str, la: str, lb: str, k: int = 10) -> None:
    """The k datasets where b gains most and loses most against a."""
    pa, pb = per_ds(a), per_ds(b)
    ks = sorted(set(pa) & set(pb), key=lambda d: pb[d] - pa[d])
    sel = ks[:k] + ks[-k:]
    d = [pb[x] - pa[x] for x in sel]
    _fig, ax = plt.subplots(figsize=(7, 0.22 * len(sel) + 0.8))
    ax.barh(range(len(sel)), d, color=[DOMAIN_COLOR[DOMAINS[x]] for x in sel])
    ax.set_yticks(range(len(sel)), [f"{x[:28]} ({pa[x]:.0f}→{pb[x]:.0f})" for x in sel], fontsize=6)
    ax.axvline(0, color="k", lw=0.8)
    ax.set_xlabel(f"mAP {lb} − {la}")
    ax.set_title(f"largest losses (top) and gains (bottom) of {lb} vs {la}", fontsize=9)
    plt.show()


def ds_table(datasets: list[str], rows: list[tuple[str, str]], key: str = "mAP") -> None:
    head = ["dataset"] + [label for label, _ in rows]
    lines = ["| " + " | ".join(head) + " |", "|---|" + "---:|" * len(rows)]
    for d in datasets:
        cells = [d]
        for _, name in rows:
            v = per_ds(name, key).get(d)
            cells.append("–" if v is None else f"{v:.1f}")
        lines.append("| " + " | ".join(cells) + " |")
    md("\n".join(lines) + f"\n\n({key}; sources: " + ", ".join(f"`{n}`" for _, n in rows) + ")")


def ladder(steps: list[tuple[str, str]], title: str) -> None:
    v = [res(n)["summary"]["mAP"] for _, n in steps]
    _fig, ax = plt.subplots(figsize=(7, 0.3 * len(steps) + 0.8))
    ax.barh(range(len(v)), v, color="#4c78a8")
    ax.set_yticks(range(len(v)), [s for s, _ in steps], fontsize=7)
    ax.invert_yaxis()
    for i, x in enumerate(v):
        ax.text(x + 0.2, i, f"{x:.2f}", va="center", fontsize=7)
    ax.set_xlabel("mAP")
    ax.set_title(title, fontsize=9)
    plt.show()


# ----------------------------------------------------------------------------- MLLM / agents


def raw_answers(pipe: str, ds: str, iids: list[str], chars: int = 400) -> None:
    """Raw MLLM answers (test.raw.jsonl) next to the parsed record."""
    path = PIPES.get(pipe, pipe)
    split = iids[0].split("/")[0]
    raw = _read_jsonl(CACHE / path / ds / f"{split}.raw.jsonl")
    nm = names(ds, split)
    md(f"**{pipe} on {ds}** — class names given: {nm}")
    for iid in iids:
        r = raw.get(iid, {}).get("raw", "(no raw answer cached)")
        p = pred(pipe, ds, iid) or {"boxes": []}
        show_text(
            " ".join(r[:chars].split()) + (" …" if len(r) > chars else ""),
            f"`{iid}` raw answer → {len(p['boxes'])} boxes kept after parsing",
        )


def name_expansions(ds: str, model: str = "mistral-large-4", k: int = 8) -> None:
    f = common.CONFIG / "names" / f"{model}.json"
    ex = json.loads(f.read_text()).get(ds)
    if not ex:
        md(f"(no expansion of {ds} in `{f.name}`)")
        return
    items = ex.items() if isinstance(ex, dict) else [(e[0], e[1:]) for e in ex]
    lines = [f"Name expansions by {model} for **{ds}** (first {k}):", ""]
    lines += [f"- `{n}` → " + "; ".join(v) for n, v in list(items)[:k]]
    md("\n".join(lines))


def _records(tag: str) -> dict[str, dict]:
    out = {}
    f = CACHE / "agent_c" / tag / "records.jsonl"
    if f.exists():
        for line in f.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                out[r.get("image_id_full") or f"{r.get('dataset')}/{r.get('image_id')}"] = r
    return out


def agent_trace(pipe: str, ds: str, iid: str, chars: int = 160) -> None:
    """Summary of one agent run: every tool call (from the MCP server log) and the final text."""
    tag = PIPES.get(pipe, pipe).split("/")[-1]
    raw_tag = tag.replace("_m0.3_0.1", "")
    rec = _records(raw_tag).get(f"{ds}/{iid}", {})
    ra = CACHE / "agent_c" / raw_tag / "run_args.json"
    model = rec.get("model_id") or (json.loads(ra.read_text()).get("model") if ra.exists() else "?")
    tf = CACHE / "agent_c" / raw_tag / "transcripts" / f"{ds}__{iid.replace('/', '_')}.tools.jsonl"
    lines = [
        f"**{pipe}** on `{ds}/{iid}` — model `{model}`, "
        f"wall {rec.get('wall_s', '?')} s, turns {rec.get('num_turns', '?')}, "
        f"audit_ok {rec.get('audit_ok', '?')}, submitted {rec.get('submitted', '?')}",
        "",
    ]
    if tf.exists():
        for i, line in enumerate(tf.read_text().splitlines(), 1):
            t = json.loads(line)
            args = json.dumps(t.get("args", {}))
            if len(args) > chars:
                args = args[:chars] + "…"
            first = (t.get("text") or "").splitlines()[0][:chars] if t.get("text") else ""
            lines.append(f"{i}. `{t['tool']}` {args}  \n   → {first}")
    else:
        lines.append("(no tool log for this image)")
    if rec.get("final_text"):
        ft = " ".join(rec["final_text"].split("\n\n")[0].split())  # first paragraph only
        lines += ["", f"Final message (first paragraph): *{ft[:400]}*"]
    md("\n".join(lines))


def agent_stats(pipe: str) -> dict:
    tag = PIPES.get(pipe, pipe).split("/")[-1].replace("_m0.3_0.1", "")
    recs = list(_records(tag).values())
    calls = [len(r.get("tool_calls", [])) for r in recs]
    return {
        "images": len(recs),
        "submitted": sum(bool(r.get("submitted")) for r in recs),
        "audit_ok": sum(bool(r.get("audit_ok", True)) for r in recs),
        "tool_calls_per_image": float(np.mean(calls)) if calls else float("nan"),
        "wall_s_per_image": float(np.mean([r.get("wall_s", np.nan) for r in recs]))
        if recs
        else float("nan"),
    }


def size_ratio(pipe: str, ds: str, iids: list[str], k: int = 10) -> float:
    """Median linear size of a pipeline's top-k boxes / median ground-truth size."""
    ps, gs = [], []
    for iid in iids:
        b, _, _ = top(pred(pipe, ds, iid), k)
        g, _ = gt(ds, iid)
        ps += list(np.sqrt((b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]))) if len(b) else []
        gs += list(np.sqrt((g[:, 2] - g[:, 0]) * (g[:, 3] - g[:, 1]))) if len(g) else []
    return float(np.median(ps) / np.median(gs)) if ps and gs else float("nan")


def mt(name: str = "mt2") -> dict[str, list[str]]:
    return json.loads((common.LISTS / f"{name}_test.json").read_text())


def new_results(since: str = "2026-11-21 01:45", pattern: str = "**/*.json") -> None:
    """Results JSONs written after ``since`` (e.g. by workstreams A and B), with their mAP."""
    import datetime as dt

    t0 = dt.datetime.fromisoformat(since).timestamp()
    rows = []
    for f in sorted(RES.glob(pattern)):
        if f.stat().st_mtime > t0 and "notebooks" not in f.parts and "methods" not in f.parts:
            try:
                s = json.loads(f.read_text())["summary"]
                rows.append(
                    f"| `{f.relative_to(RES)}` | {s['n_datasets']} | {s['mAP']:.2f} | "
                    f"{s['AP50']:.2f} |"
                )
            except (KeyError, json.JSONDecodeError, TypeError):
                continue
    if not rows:
        md(f"No new results JSON since {since}.")
        return
    md(
        f"Results JSONs written since {since} (not yet described in the text above; see "
        "`ws/A.md`, `ws/B.md` for what they are):\n\n| file | datasets | mAP | AP50 |\n"
        "|---|---:|---:|---:|\n" + "\n".join(rows)
    )


# ----------------------------------------------------------------------------- prompts


def show_text(text: str, title: str = "") -> None:
    fence = "````" if "```" in text else "```"
    display(Markdown((f"**{title}**\n\n" if title else "") + f"{fence}text\n{text}\n{fence}"))


def prompt_file(rel: str, key: str | None = None) -> None:
    """Show a prompt file verbatim (path relative to the repository; ``key`` for a JSON entry)."""
    f = ROOT / rel
    text = f.read_text()
    if key:
        text = json.loads(text)[key]
        text = json.dumps(text, indent=1) if not isinstance(text, str) else text
    show_text(text.rstrip("\n"), f"`{rel}`" + (f" → `{key}`" if key else ""))


def prompt_const(rel: str, name: str) -> None:
    """Show a string constant of a Python script verbatim (e.g. expand_names.py PROMPT)."""
    import ast

    tree = ast.parse((ROOT / rel).read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and any(
            getattr(t, "id", None) == name for t in node.targets
        ):
            show_text(ast.literal_eval(node.value), f"`{rel}` → `{name}`")
            return
    md(f"(constant {name} not found in {rel})")


def show_png(rel: str, width: int = 1400) -> None:
    """Embed an existing analysis figure as a JPEG ``width`` pixels wide."""
    import io

    from IPython.display import Image as IImage

    im = Image.open(ROOT / rel).convert("RGB")
    im = im.resize((width, round(im.height * width / im.width)), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=70)
    display(IImage(data=buf.getvalue(), format="jpeg"))


# ---- fusion pipeline (configs/pipelines/p10_fusion) ------------------------------------------------
def _fusion_yaml(name: str) -> dict:
    import yaml

    return yaml.safe_load((ROOT / "configs/pipelines/p10_fusion" / name).read_text())


def sources_table() -> None:
    """Every box source of the fusion pipeline: family, setting, how it is called, cost, result
    alone on the full test (sources.yaml + the results JSONs)."""
    src = _fusion_yaml("sources.yaml")["sources"]
    lines = [
        "| Source | Model | Family | Setting | Prompted with | Cost per image | Alone, full test |",
        "|---|---|---|---|---|---|---:|",
    ]
    for k, s in src.items():
        c = s.get("cost", {})
        cost = (
            f"{c['gpu_s_per_image']:.2f} GPU-s"
            if "gpu_s_per_image" in c
            else (
                f"${c['api_usd_per_image']}"
                if "api_usd_per_image" in c
                else ("subscription" if "subscription" in c else "not measured")
            )
        )
        f = (s.get("results") or {}).get("test")
        alone = (
            f"{res(f[:-5])['summary']['mAP']:.2f}"
            if f
            else ("mt5 only" if s.get("coverage") else "")
        )
        lines.append(
            f"| `{k}` | {s['model']} | {s['family']} | {s['setting']} | {s['names']} | {cost} "
            f"| {alone} |"
        )
    md("\n".join(lines))


def source_calls(keys: list[str]) -> None:
    """How each of these sources is called (``how``) and the exact model step (``call``)."""
    src = _fusion_yaml("sources.yaml")["sources"]
    out = []
    for k in keys:
        s = src[k]
        out.append(f"**`{k}`** — {s['model']}. {s.get('how', '').strip()}\n\n```bash\n"
                   f"{s.get('call', '(see configs/pipelines/p20_finetune)').strip()}\n```")  # fmt: skip
    md("\n\n".join(out))


def variants_table(names: list[str], evalset: str = "test", labels: dict | None = None) -> None:
    """Variants of the fusion pipeline on one evaluation set: sources and weights, judge, mAP,
    AP50, per-domain mAP (current and archived variants + the results JSONs)."""
    from ovannot.rf100vl.recipe import load_variants  # variants.yaml + variants_archive.yaml

    var = load_variants(ROOT / "configs/pipelines/p10_fusion")
    lines = [
        "| Variant | Sources (weight) | mAP | AP50 | "
        + " | ".join(d[:3] for d in DOMAIN_ORDER)
        + " | Results JSON |",
        "|---|---|---:|---:|" + "---:|" * len(DOMAIN_ORDER) + "---|",
    ]
    for n in names:
        v = var[n]
        f = v.get("eval", {}).get(evalset)
        src = ", ".join(f"{k}:{w:g}" for k, w in v["src"].items()) + (
            " → judge" if v.get("judge") else ""
        )
        label = (labels or {}).get(n, f"`{n}`")
        if not f or not (RES / f).exists():
            lines.append(
                f"| {label} | {src} | (not run on {evalset}) |" + " |" * (len(DOMAIN_ORDER) + 2)
            )
            continue
        s = res(f[:-5])["summary"]
        doms = " | ".join(f"{s['per_domain'].get(d, float('nan')):.1f}" for d in DOMAIN_ORDER)
        lines.append(f"| {label} | {src} | **{s['mAP']:.2f}** | {s['AP50']:.2f} | {doms} | `{f}` |")
    md("\n".join(lines))


def tuning_grid(name: str) -> None:
    """The dev grid of ``tune_fusion.py`` (results/metrics/<name>_tuning_dev_valid.json)."""
    g = json.loads((RES / f"{name}_tuning_dev_valid.json").read_text())
    ious = sorted({x["iou"] for x in g["grid"]})
    ws = sorted({x["w_mllm"] for x in g["grid"]})
    cell = {(x["w_mllm"], x["iou"]): x["mAP"] for x in g["grid"]}
    best = (g["best"]["w_mllm"], g["best"]["iou"])
    lines = ["| MLLM weight w \\ IoU | " + " | ".join(f"{i:g}" for i in ious) + " |",
             "|---|" + "---:|" * len(ious)]  # fmt: skip
    for w in ws:
        row = [
            (f"**{cell[(w, i)]:.2f}**" if (w, i) == best else f"{cell[(w, i)]:.2f}") for i in ious
        ]
        lines.append(f"| {w:g} | " + " | ".join(row) + " |")
    md("\n".join(lines) + f"\n\nDev mAP, {len(g['datasets'])} dev datasets; sources: "
       + ", ".join(f"`{s}`" for s in g["sources"]) + f". Source: `metrics/{name}_tuning_dev_valid.json`.")  # fmt: skip


# ---- AP as a function of the IoU threshold (results/analysis/iou_curve.json) ---------------
# Categorical slots 1-6 of the dataviz reference palette, in fixed order (validated for adjacent
# pairs on lines); a series keeps its colour in every chart (assigned by name, not by rank).
IOU_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
IOU_CURVE = ROOT / "results" / "analysis" / "iou_curve.json"


def iou_curves(names: list[str], title: str = "") -> None:
    """AP and recall against the IoU threshold at which a detection counts as correct, one line
    per pipeline (``ovannot.rf100vl.analysis.iou_curve``), then the same numbers as a table."""
    data = json.loads(IOU_CURVE.read_text())
    t = np.array(data["thresholds"])
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), sharex=True)
    for ax, key, ylab in (
        (axes[0], "AP", "AP (%), mean over the datasets"),
        (axes[1], "recall", "recall (%), mean over the datasets"),
    ):
        ax.axvspan(0.5, 0.95, color="0.92", lw=0, zorder=0)
        ax.text(0.725, 1.0, "range averaged by mAP@[.50:.95]", transform=ax.get_xaxis_transform(),
                ha="center", va="bottom", fontsize=7, color="0.35")  # fmt: skip
        for k, n in enumerate(names):
            p = data["pipelines"][n]
            ax.plot(t, p[key], color=IOU_COLORS[k % len(IOU_COLORS)], lw=2, marker="o", ms=3,
                    label=p["label"], zorder=3)  # fmt: skip
        ax.set_xlabel("IoU threshold t (a box counts as correct if IoU ≥ t)")
        ax.set_ylabel(ylab)
        ax.set_xlim(0.03, 0.97)
        ax.set_ylim(0, None)
        ax.set_xticks(np.round(np.arange(0.1, 0.91, 0.1), 1))
        ax.grid(alpha=0.25, lw=0.6)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].legend(fontsize=7, frameon=False, loc="lower left")
    if title:
        fig.suptitle(title, fontsize=10, y=1.04)
    plt.show()
    cols = [0.1, 0.3, 0.5, 0.75, 0.9]
    idx = [int(np.argmin(abs(t - c))) for c in cols]
    off = (t >= 0.5 - 1e-9) & (t <= 0.95 + 1e-9)
    lines = [
        "| pipeline | " + " | ".join(f"AP@{c:g}" for c in cols)
        + " | mAP@[.50:.95] | AP@0.9 / AP@0.5 | " + " | ".join(f"recall@{c:g}" for c in cols) + " |",
        "|---|" + "---:|" * (2 * len(cols) + 2),
    ]  # fmt: skip
    for n in names:
        p = data["pipelines"][n]
        ap, rc = np.array(p["AP"]), np.array(p["recall"])
        lines.append(
            f"| {p['label']} | " + " | ".join(f"{ap[i]:.1f}" for i in idx)
            + f" | **{ap[off].mean():.2f}** | {ap[idx[4]] / ap[idx[2]]:.2f} | "
            + " | ".join(f"{rc[i]:.1f}" for i in idx) + " |"
        )  # fmt: skip
    sets = sorted({data["pipelines"][n]["evalset"] for n in names})
    md(
        "\n".join(lines) + f"\n\nSource: `results/analysis/iou_curve.json` (`python -m "
        "ovannot.rf100vl.analysis.iou_curve`, frozen matching with `params.iouThrs` = 0.05…0.95), "
        f"evaluation set: {', '.join(sets)}. The mAP column is the mean of the points 0.50…0.95 and "
        "equals the stored results JSON of each row (checked per dataset by the script)."
    )


# ---- one agent run in full (Codex transcript: every tool call, its text and its images) ----
def _b64_image(data: str) -> Image.Image:
    import base64
    import io

    return Image.open(io.BytesIO(base64.b64decode(data))).convert("RGB")


def _show_b64(data: str, width: int | None = None) -> None:
    import base64

    from IPython.display import Image as IImage

    display(IImage(data=base64.b64decode(data), format="jpeg", width=width))


def agent_full_trace(tag: str, ds: str, iid: str, user_template: str) -> None:
    """Everything one Codex agent run saw and did on one image, in order.

    The first message is rebuilt with the harness's own code (``agent.run.make_session``,
    ``user_text``, ``first_images``; candidates from ``fused/five`` for C2) and checked against
    the boxes the agent submitted; tool answers (text and images) are read from the run's
    transcript ``cache/rf100vl/agent_c/<tag>/transcripts/<ds>__<id>.jsonl``, i.e. exactly what the
    model received."""
    import shutil

    from ovannot.rf100vl.agent.run import first_images, make_session, user_text
    from ovannot.rf100vl.agent.tools import Session

    run_dir = CACHE / "agent_c" / tag
    args = json.loads((run_dir / "run_args.json").read_text())
    rec = _records(tag)[f"{ds}/{iid}"]
    events = [
        json.loads(x)
        for x in (run_dir / "transcripts" / f"{ds}__{iid.replace('/', '_')}.jsonl")
        .read_text()
        .splitlines()
        if x.strip()
    ]
    # ---- first message, rebuilt
    prior = CACHE / "fused" / "five" if args.get("prior") else None
    sdir = make_session(
        ds, "test", iid, "-", int(args["max_calls"]), prior, int(args.get("prior_k", 40))
    )
    try:
        sess = Session(sdir)
        text = user_text(sess, (ROOT / user_template).read_text())
        imgs = first_images(sess)
        sub = rec["submission"]
        worst = max(
            (
                max(abs(a - b / sess.scale) for a, b in zip(box, sess.dets[src][0], strict=True))
                for box, src in zip(sub["boxes"], sub["src"], strict=True)
                if src.startswith("p")
            ),
            default=0.0,
        )
        scale, dw, dh = sess.scale, sess.dw, sess.dh
        full = sess.display.copy()
    finally:
        shutil.rmtree(sdir, ignore_errors=True)
    usage = [e["usage"] for e in events if e.get("type") == "turn.completed"]
    tok = {k: sum(u.get(k, 0) for u in usage) for k in usage[0]} if usage else {}
    md(
        f"**Run** `{tag}`: model `{args['model']}`, reasoning effort {args.get('effort')}, image "
        f"`{ds}` `{iid}` ({dw} × {dh} px as shown, scale {scale:g}), wall time {rec['wall_s']} s, "
        f"{len(rec['tool_calls'])} tool calls, audit ok: {rec['audit_ok']}. Tokens: "
        f"{tok.get('input_tokens', 0):,} input ({tok.get('cached_input_tokens', 0):,} of them "
        f"cached), {tok.get('output_tokens', 0):,} output, of which "
        f"{tok.get('reasoning_output_tokens', 0):,} reasoning. Codex does not write the reasoning "
        "text to its event log, so the trace below has the calls, their answers and the final "
        "message, not the model's thoughts.\n\n"
        f"**Step 0: the message the model receives.** One user message: the system prompt "
        f"(`{Path(args['system']).name}`, verbatim in the prompts above), a line `---`, then the "
        f"text below; {len(imgs)} images attached (`-i`): the image, then the image with the "
        f"candidates drawn. Rebuilt with the harness's code; the boxes of the candidates the agent "
        f"submitted match its submission within {worst:.1f} px (clipping to the image border)."
        f"\n\n```text\n{text}```"
    )
    for k, b64 in enumerate(imgs, 1):
        md(f"*Attached image {k} of {len(imgs)}*")
        _show_b64(b64, width=min(900, 2 * dw))
    # ---- tool calls, in order
    step = 0
    for e in events:
        it = e.get("item") or {}
        if e.get("type") != "item.completed":
            continue
        if it.get("type") == "agent_message":
            md(f"**Final message of the agent:** {it.get('text') or '(empty)'}")
            continue
        if it.get("type") != "mcp_tool_call":
            continue
        step += 1
        tool, a = it["tool"], it.get("arguments") or {}
        content = (it.get("result") or {}).get("content", []) or []
        txt = "\n".join(c["text"] for c in content if c.get("type") == "text")
        ims = [c["data"] for c in content if c.get("type") == "image"]
        head = f"**Step {step}: `{tool}`** `{json.dumps(a)}`"
        if tool == "detect":
            first = "; ".join(x for x in txt.splitlines() if x.startswith("query"))
            md(
                f"{head}\n\nAnswer (text only, no image): {first}\n\n<details><summary>full "
                f"answer, as the model read it</summary>\n\n```text\n{txt}\n```\n</details>"
            )
        elif tool == "submit":
            rows = "\n".join(
                f"| {x.get('id', '')} | {x.get('label', '')} | {x.get('score', '')} |"
                for x in a.get("ids", [])
            )
            md(
                f"**Step {step}: `submit`** (its `ids` argument)\n\n| id | label | score |\n"
                f"|---|---|---:|\n{rows}\n\nAnswer: {txt}"
            )
        else:
            md(f"{head}\n\nAnswer: {txt}" if txt else head)
        if ims and tool == "zoom":
            r = a["region"]
            crop = _b64_image(ims[0])
            _fig, (a0, a1) = plt.subplots(
                1,
                2,
                figsize=(10, 2.6),
                gridspec_kw={"width_ratios": [dw / dh, crop.width / crop.height]},
            )
            a0.imshow(full)
            a0.add_patch(plt.Rectangle((r[0], r[1]), r[2] - r[0], r[3] - r[1], fill=False,
                                       ec="#ff2020", lw=1.6))  # fmt: skip
            a0.set_title("where: the zoomed region on the image", fontsize=8)
            a1.imshow(crop)
            a1.set_title(f"what the model received ({crop.width} × {crop.height} px)", fontsize=8)
            for ax in (a0, a1):
                ax.axis("off")
            plt.show()
        elif ims:
            for d in ims:
                _show_b64(d, width=900)


# ---- agent v3 (short prompt, 0-shot / 1-shot; open-loop backend) ----------------------------
V3_RUNS = [  # (label, run tag under cache/rf100vl/agent_c, setting)
    ("Qwen3.5-122B v3 0-shot, dev10", "v3_q122_s0_dev", "zero_shot"),
    ("Qwen3.5-122B v3 1-shot, dev10", "v3_q122_s1_dev", "few_shot"),
    ("Qwen3.5-122B v3 0-shot, test10", "v3_q122_s0_test", "zero_shot"),
    ("Qwen3.5-122B v3 1-shot, test10", "v3_q122_s1_test", "few_shot"),
]


def _tool_log(tag: str, ds: str, iid: str) -> list[dict]:
    f = CACHE / "agent_c" / tag / "transcripts" / f"{ds}__{iid.replace('/', '_')}.tools.jsonl"
    return [json.loads(x) for x in f.read_text().splitlines() if x.strip()] if f.exists() else []


def agent_v3_stats(runs: list[tuple[str, str, str]] | None = None) -> None:
    """What each v3 run did, per image (mean over its images), from ``records.jsonl`` and the tool
    logs of ``cache/rf100vl/agent_c/<tag>/``: completeness, boxes, tool calls, turns, time, tokens."""
    lines = [
        "| run | setting | images (audit ok / submitted / empty) | failed model calls "
        "| boxes submitted / GT boxes | tool calls (detect, zoom, show_boxes) | tool errors "
        "| turns | reminders / forced submit | wall s (mean, max) | input tokens | output tokens |",
        "|---|---|---|---:|---|---|---:|---:|---|---|---:|---:|",
    ]
    for label, tag, setting in runs or V3_RUNS:
        recs = list(_records(tag).values())
        n = max(len(recs), 1)
        subs = [(r.get("submission") or {}).get("boxes", []) for r in recs]
        ngt = [len(gt(r["dataset"], r["image_id"])[1]) for r in recs]
        logs = [_tool_log(tag, r["dataset"], r["image_id"]) for r in recs]
        cnt = {k: sum(c == k for r in recs for c in r.get("tool_calls", [])) for k in ("detect", "zoom", "show_boxes")}  # fmt: skip
        wall = [r.get("wall_s", np.nan) for r in recs]
        lines.append(
            f"| {label} | `{setting}` | {len(recs)} ({sum(bool(r.get('audit_ok')) for r in recs)} / "
            f"{sum(bool(r.get('submitted')) for r in recs)} / {sum(not s for s in subs)}) "
            f"| {sum(len(r.get('errors') or []) for r in recs)} "
            f"| {sum(map(len, subs)) / n:.1f} / {sum(ngt) / n:.1f} "
            f"| {sum(cnt.values()) / n:.1f} ({', '.join(f'{v / n:.1f}' for v in cnt.values())}) "
            f"| {sum(bool(t.get('error')) for lg in logs for t in lg)} "
            f"| {np.mean([r.get('turns', np.nan) for r in recs]):.1f} "
            f"| {sum(r.get('nudges', 0) for r in recs)} / {sum(bool(r.get('forced_submit')) for r in recs)} "
            f"| {np.mean(wall):.0f}, {np.max(wall):.0f} "
            f"| {np.mean([r['usage']['input_tokens'] for r in recs]):,.0f} "
            f"| {np.mean([r['usage']['output_tokens'] for r in recs]):,.0f} |"
        )  # fmt: skip
    md(
        "\n".join(lines)
        + "\n\nPer image, mean over the run's images unless stated. *Failed model calls*: errors of "
        "the chat API (an image with one is not recorded and is re-run; none here). *Tool errors*: "
        "a tool call the tool refused (e.g. a zoom region outside the image), counted from the "
        'tool logs. *Reminders*: turns without a tool call, answered with "Use the tools; finish '
        'with submit.". Tokens: as reported by vLLM, summed over the turns of an image (each turn '
        "re-sends the whole conversation). Source: `cache/rf100vl/agent_c/<tag>/records.jsonl` and "
        "`transcripts/*.tools.jsonl`."
    )


def agent_pair(tag_a: str, tag_b: str, la: str, lb: str) -> None:
    """Per image, what two runs on the same images submitted: boxes, true positives at IoU 0.5,
    right box with the wrong class, and the classes used (``viz.match`` on all submitted boxes)."""
    ra, rb = _records(tag_a), _records(tag_b)
    lines = [
        f"| image | GT boxes (classes) | {la}: boxes / TP / wrong cls | {lb}: boxes / TP / wrong cls "
        f"| classes submitted ({la} → {lb}) |",
        "|---|---|---|---|---|",
    ]
    for key in ra:
        ds, iid = key.split("/", 1)
        nm = names(ds, iid.split("/")[0])
        gtb, gtl = gt(ds, iid)
        cells, used = [], []
        for r in (ra.get(key), rb.get(key)):
            sub = (r or {}).get("submission") or {"boxes": [], "scores": [], "labels": []}
            b, _s, lab = top(sub, 500)
            st = match(b, lab, gtb, gtl, 0.5)
            cells.append(f"{len(b)} / {st.count('tp')} / {st.count('cls')}")
            used.append(", ".join(sorted({nm[x] for x in lab})) or "–")
        gtc = ", ".join(sorted({nm[x] for x in gtl}))
        ch = used[0] if used[0] == used[1] else f"{used[0]} → {used[1]}"
        lines.append(
            f"| `{ds[:28]}` `{iid}` | {len(gtl)} ({gtc}) | {cells[0]} | {cells[1]} | {ch} |"
        )
    md(
        "\n".join(lines)
        + "\n\nTP = submitted box of the right class at IoU ≥ 0.5 with a ground-truth box not yet "
        "taken; *wrong cls* = IoU ≥ 0.5 with a ground-truth box of another class only. Computed "
        "here from the cached submissions (`viz.match`), as in the image figures; the mAP is in the "
        "tables above."
    )


def agent_example(ds: str, split: str, iid: str) -> None:
    """The 1-shot example exactly as the v3 harness builds it for ``ds`` (``agent.run.make_session``
    with ``shots=1``: one image of the 10-shot ``train`` split, labels drawn, and its text)."""
    import shutil

    from ovannot.rf100vl.agent.run import make_session, pick_example
    from ovannot.rf100vl.agent.tools import Session

    im, _anns = pick_example(ds)
    sdir = make_session(ds, split, iid, "-", 12, shots=1)
    try:
        sess = Session(sdir)
        b64, text = sess.example_b64(), sess.example_text()
    finally:
        shutil.rmtree(sdir, ignore_errors=True)
    md(f"**1-shot example of `{ds}`**: `train/{im['id']}` (`{im['file_name']}`). Text given with "
       f"it:\n\n```text\n{text}\n```")  # fmt: skip
    _show_b64(b64, width=520)


def agent_open_trace(tag: str, ds: str, iid: str, chars: int = 420) -> None:
    """One open-loop (vLLM / Mistral API) agent run, turn by turn, from its transcript: the
    model's text (first ``chars`` characters), its tool calls and the first line of each answer.
    Images are not stored in the transcript (``<image>``)."""
    f = CACHE / "agent_c" / tag / "transcripts" / f"{ds}__{iid.replace('/', '_')}.jsonl"
    msgs = [json.loads(x) for x in f.read_text().splitlines() if x.strip()]
    rec = _records(tag).get(f"{ds}/{iid}", {})
    u = rec.get("usage", {})
    lines = [
        f"**`{tag}`** on `{ds}` `{iid}`: {rec.get('turns')} turns, {len(rec.get('tool_calls', []))} "
        f"tool calls, {rec.get('wall_s')} s, {u.get('input_tokens', 0):,} input / "
        f"{u.get('output_tokens', 0):,} output tokens.",
        "",
    ]
    turn = 0
    for m in msgs[2:]:  # after the system prompt and the first user message
        if m["role"] == "assistant":
            turn += 1
            t = " ".join((m.get("content") or "").split())
            t = (t[:chars] + "…") if len(t) > chars else t
            calls = "; ".join(
                f"`{c['function']['name']}` `{c['function'].get('arguments', '')[:200]}`"
                for c in m.get("tool_calls") or []
            )
            lines.append(f"{turn}. *{t or '(no text)'}*  \n   → {calls or '(no tool call)'}")
        elif m["role"] == "tool":
            first = (m.get("content") or "").splitlines()
            lines.append(f"   ← {first[0][:200] if first else ''}")
        elif m["role"] == "user" and isinstance(m.get("content"), str):
            lines.append(f'   (harness: "{m["content"]}")')
    md("\n".join(lines))


def agent_examples(lists: list[str]) -> None:
    """The 1-shot example of each dataset of image lists (``configs/rf100vl/lists/<name>.json``),
    as ``agent.run.pick_example`` chooses it: train image, boxes, classes shown / classes."""
    from ovannot.rf100vl.agent.run import pick_example

    lines = [
        "| list | dataset | example (10-shot `train` split) | labelled boxes | classes shown / classes "
        "| classes shown |",
        "|---|---|---|---:|---|---|",
    ]
    for name in lists:
        for ds in json.loads((common.LISTS / f"{name}.json").read_text()):
            im, anns = pick_example(ds)
            nm = names(ds, "train")
            cid = coco(ds, "train")["_cat_index"]
            shown = sorted({nm[cid[a["category_id"]]] for a in anns})
            lines.append(
                f"| {name} | `{ds}` | `train/{im['id']}` ({im['width']}×{im['height']}) "
                f"| {len(anns)} | {len(shown)} / {len(nm)} | {', '.join(shown)} |"
            )
    md("\n".join(lines))


# ---- worked example of the metric (frozen evaluation on a toy dataset) ---------------------------
# Two images, two classes. Each prediction is built to show one case of the matching; the TP/FP
# labels are read from pycocotools' own matching (COCOeval.evalImgs, the engine of
# ovannot.eval.detection.coco_map, same parameters), the AP numbers from coco_map itself.
TOY_GT = [  # (image, class, box x0 y0 x1 y1)
    (1, "cat", (10, 10, 60, 60)),
    (1, "cat", (100, 100, 160, 160)),
    (1, "dog", (20, 120, 80, 180)),
    (2, "cat", (40, 40, 120, 120)),
    (2, "dog", (130, 20, 190, 80)),
]
TOY_PRED = [  # (image, class, box, score, what it illustrates)
    (1, "cat", (10, 10, 60, 60), 0.95, "exact box on cat 1"),
    (1, "cat", (12, 12, 62, 62), 0.90, "second box on cat 1 (duplicate)"),
    (1, "cat", (20, 120, 80, 180), 0.85, "box on the dog, labelled cat (wrong class)"),
    (1, "cat", (92, 92, 168, 168), 0.70, "loose box on cat 2 (IoU 0.62)"),
    (2, "cat", (44, 44, 120, 120), 0.60, "slightly tight box on cat 3 (IoU 0.90)"),
    (1, "dog", (22, 122, 80, 178), 0.80, "good box on the dog (IoU 0.90)"),
    (2, "dog", (150, 150, 190, 190), 0.30, "box on nothing, ranked last (unmatched)"),
]


def _toy(preds: list | None = None) -> tuple[dict, list[dict]]:
    cats = ["cat", "dog"]
    coco = {
        "images": [{"id": i, "width": 200, "height": 200, "file_name": f"{i}.jpg"} for i in (1, 2)],
        "categories": [{"id": k + 1, "name": c} for k, c in enumerate(cats)],
        "annotations": [
            {"id": k + 1, "image_id": im, "category_id": cats.index(c) + 1, "iscrowd": 0,
             "bbox": [b[0], b[1], b[2] - b[0], b[3] - b[1]], "area": (b[2] - b[0]) * (b[3] - b[1])}
            for k, (im, c, b) in enumerate(TOY_GT)
        ],
    }  # fmt: skip
    res = [
        {"image_id": im, "category_id": cats.index(c) + 1, "score": s,
         "bbox": [b[0], b[1], b[2] - b[0], b[3] - b[1]]}
        for im, c, b, s, _ in (preds or TOY_PRED)
    ]  # fmt: skip
    return coco, res


def _toy_eval(coco: dict, res: list[dict]):
    import contextlib
    import io
    from copy import deepcopy

    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    from ovannot.eval.detection import MAX_DETS

    with contextlib.redirect_stdout(io.StringIO()):
        g = COCO()
        g.dataset = deepcopy(coco)
        g.createIndex()
        d = g.loadRes(deepcopy(res))
        ev = COCOeval(g, d, "bbox")
        ev.params.maxDets = list(MAX_DETS)
        ev.evaluate()
        ev.accumulate()
    return ev


def metric_walkthrough() -> None:
    """The metric on a toy dataset, step by step: each prediction's IoU and TP/FP status at
    t = 0.50 and 0.75 (pycocotools' matching), the PR curve of one class, AP per class and per
    threshold, mAP, and what moving one false positive to the top of the ranking costs."""
    from ovannot.eval.detection import coco_map

    coco, res = _toy()
    ev = _toy_eval(coco, res)
    thr = list(np.round(ev.params.iouThrs, 2))
    gt_by = {(a["image_id"], a["category_id"]): [] for a in coco["annotations"]}
    for a in coco["annotations"]:
        gt_by[(a["image_id"], a["category_id"])].append(a)
    allgt = coco["annotations"]
    dt_status: dict[tuple, dict] = {}  # (image, class, score) -> {t: matched gt id or 0}
    for e in ev.evalImgs:
        if e is None or e["aRng"] != ev.params.areaRng[0]:
            continue
        for j, sc in enumerate(e["dtScores"]):
            dt_status[(e["image_id"], e["category_id"], sc)] = {
                t: int(e["dtMatches"][k, j]) for k, t in enumerate(thr)
            }

    def xyxy(b):
        return np.array([[b[0], b[1], b[0] + b[2], b[1] + b[3]]], float)

    def why(r, t, st):
        if st[t]:
            return "TP"
        same = gt_by.get((r["image_id"], r["category_id"]), [])
        ious = [float(iou(xyxy(r["bbox"]), xyxy(a["bbox"]))[0, 0]) for a in same]
        if ious and max(ious) >= t:
            return "FP: duplicate"
        if ious and max(ious) > 0.1:
            return "FP: loose / misplaced"
        other = [
            a
            for a in allgt
            if a["image_id"] == r["image_id"] and a["category_id"] != r["category_id"]
        ]
        if any(float(iou(xyxy(r["bbox"]), xyxy(a["bbox"]))[0, 0]) >= t for a in other):
            return "FP: wrong class"
        return "FP: unmatched"

    cats = {c["id"]: c["name"] for c in coco["categories"]}
    lines = [
        "| rank in its class | image | class | score | best IoU, same class | at t = 0.50 | at t = 0.75 | built as |",
        "|---:|---:|---|---:|---:|---|---|---|",
    ]
    for cid in cats:
        rows = sorted([(r, p) for r, p in zip(res, TOY_PRED, strict=True) if r["category_id"] == cid],
                      key=lambda x: -x[0]["score"])  # fmt: skip
        for k, (r, p) in enumerate(rows, 1):
            st = dt_status[(r["image_id"], cid, r["score"])]
            same = gt_by.get((r["image_id"], cid), [])
            bi = max(
                (float(iou(xyxy(r["bbox"]), xyxy(a["bbox"]))[0, 0]) for a in same), default=0.0
            )
            lines.append(
                f"| {k} | {r['image_id']} | {cats[cid]} | {r['score']:.2f} | {bi:.2f} "
                f"| {why(r, 0.5, st)} | {why(r, 0.75, st)} | {p[4]} |"
            )
    md("**Step 1: match each prediction** (per class, highest score first; pycocotools' matching):\n\n"
       + "\n".join(lines)
       + f"\n\nGround truth: {sum(a['category_id'] == 1 for a in allgt)} cats, "
       f"{sum(a['category_id'] == 2 for a in allgt)} dogs, on 2 images. The dog of image 2 has no "
       "box at all (a **missed object**): the recall of class dog stops at 1/2, and the precision "
       "counts as 0 beyond it. The loose box is a TP up to t = 0.60 and an FP above: tightness "
       "alone moves it.")  # fmt: skip

    prec = ev.eval["precision"][:, :, :, 0, -1]  # [T, R, K]
    rec_pts = ev.params.recThrs
    _, ax = plt.subplots(figsize=(5.2, 3.2))
    for ti, ls in ((0, "-"), (5, "--")):
        ax.step(rec_pts, np.clip(prec[ti, :, 0], 0, None), where="post", ls=ls, lw=2,
                color=IOU_COLORS[ti // 5], label=f"cat, t = {thr[ti]:.2f}: AP {prec[ti, :, 0].mean() * 100:.1f}")  # fmt: skip
    ax.set_xlabel("recall")
    ax.set_ylabel("interpolated precision")
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=8, frameon=False)
    ax.set_title("Step 2: precision-recall curve of class cat", fontsize=9)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    plt.show()

    head = "| class | " + " | ".join(f"{t:.2f}" for t in thr) + " | mean = AP@[.50:.95] |"
    lines = [head, "|---|" + "---:|" * (len(thr) + 1)]
    for k, cid in enumerate(ev.params.catIds):
        ap = [float(prec[i, :, k].mean()) * 100 for i in range(len(thr))]
        lines.append(
            f"| {cats[cid]} | " + " | ".join(f"{a:.1f}" for a in ap) + f" | **{np.mean(ap):.1f}** |"
        )
    m = coco_map(coco, res)
    m2 = coco_map(coco, [dict(r, score=0.99) if r["score"] == 0.30 else r for r in res])
    md("**Step 3: AP per class at each IoU threshold t**, then the mean over thresholds and classes:\n\n"
       + "\n".join(lines)
       + f"\n\n`ovannot.eval.detection.coco_map` on this toy dataset: **mAP = {m['mAP'] * 100:.1f}**, "
       f"AP50 = {m['AP50'] * 100:.1f} (= mean of the two class rows). "
       f"**Same predictions, but the dog box on nothing scored 0.99 instead of 0.30:** mAP "
       f"{m2['mAP'] * 100:.1f}, AP50 {m2['AP50'] * 100:.1f}: a false positive costs only when it "
       "outranks true positives. On RF100-VL this per-dataset mAP is then averaged over the 100 "
       "datasets, each with the same weight.")  # fmt: skip
