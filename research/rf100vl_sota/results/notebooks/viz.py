"""Shared loading and plotting code for the RF100-VL result notebooks (CPU only).

Reads only cached predictions and results JSONs; never calls a model.

- Predictions: ``cache/sota/<path>/<dataset>/<split>.jsonl``, one record per image
  ``{"image_id", "boxes" (xyxy pixels), "scores", "labels" (index into categories sorted by id)}``.
- Ground truth and images: ``data/rf100vl/<dataset>/<split>/_annotations.coco.json`` and ``images/``.
- Results: ``research/rf100vl_sota/results/<name>.json`` (``scripts/sota/evaluate.py``).

Colours in every image figure: ground truth green; predictions blue when they match a
ground-truth box of the same class at IoU >= 0.5 (true positive), orange when they overlap a
ground-truth box at IoU >= 0.5 but with the wrong class, red otherwise (false positive).
"""

from __future__ import annotations

import json
import os
import textwrap
from functools import lru_cache
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from IPython.display import Markdown, display
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[4]
SOTA = ROOT / "research/rf100vl_sota"
RES = SOTA / "results"
CACHE = ROOT / "cache/sota"
DATA = Path(os.environ.get("OVANNOT_DATA", ROOT / "data")) / "rf100vl"
DOMAINS = json.loads((ROOT / "datasets/rf100vl/domains.json").read_text())["domains"]
DOMAIN_ORDER = ["Aerial", "Document", "Flora/Fauna", "Industrial", "Lab Imaging", "Misc", "Sport"]
DOMAIN_COLOR = dict(
    zip(
        DOMAIN_ORDER,
        ["#4c78a8", "#f58518", "#54a24b", "#b279a2", "#e45756", "#9d755d", "#72b7b2"],
        strict=False,
    )
)
C_GT, C_TP, C_CLS, C_FP = "#00e000", "#1f8fff", "#ff9900", "#ff2020"

# Short label -> prediction folder under cache/sota. "rescore:" entries are computed on the fly.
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
    # crop verifier (122B) re-scoring of five, recomputed from the cached P(yes)
    "five+verifier": "rescore:verify/q122_five_desc:fused/five",
    # agents (mini-test subsets)
    "Sonnet C1": "agent_c/c1_sonnet_mt2",
    "Sonnet C2": "agent_c/c2_sonnet_mt2_m0.3_0.1",
    "GPT C1": "agent_c/c1_gpt_mt2",
    "GPT C2": "agent_c/c2_gpt_mt2_m0.3_0.1",
    "Qwen C1t": "agent_c/q36_c1t_mt5",
    "Qwen C2": "agent_c/q36_c2_mt5_m0.3_0.1",
    # distilled student (dev valid only for now)
    "student": "proposals/ft_mmgdino_b_dist5q_t0.3",
    "teacher": "fused/five_mllmq122",
    "pseudo-labels": "thresh:0.3:fused/five_mllmq122",
}


def setup() -> None:
    """Small JPEG figures so that the executed notebooks stay light."""
    plt.rcParams.update({"figure.dpi": 80, "savefig.dpi": 80, "font.size": 9})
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
    """Verifier re-scoring, as scripts/sota/rescore.py (geo): s^(1-a) * p^a, p = p_rest beyond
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
    """Greedy COCO-style matching of score-sorted boxes: 'tp', 'cls' (right place, wrong
    class) or 'fp' (with ``with_iou``: also the IoU of each true positive)."""
    status, used, ious = [], np.zeros(len(gtl), bool), []
    m = iou(boxes, gtb) if len(gtl) and len(boxes) else np.zeros((len(boxes), len(gtl)))
    for i in range(len(boxes)):
        same = np.where((gtl == labels[i]) & ~used, m[i], 0.0)
        j = int(np.argmax(same)) if len(gtl) else -1
        if j >= 0 and same[j] >= thr:
            used[j] = True
            status.append("tp")
            ious.append(float(same[j]))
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
) -> None:
    im, s = image(ds, iid, max_side)
    ax.imshow(im)
    ax.set_xticks([]), ax.set_yticks([])
    gtb, gtl = gt(ds, iid)
    nm = names(ds, iid.split("/")[0])
    if pipe is None:
        for b, lab in zip(gtb, gtl, strict=False):
            _draw(ax, b, C_GT, s, text=nm[lab][:14] if show_labels else None)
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
            col = {"tp": C_TP, "cls": C_CLS, "fp": C_FP}
            for bi, li, si, ss in list(zip(b, lab, sc, st, strict=False))[::-1]:  # best on top
                _draw(
                    ax,
                    bi,
                    col[ss],
                    s,
                    lw=1.4,
                    text=f"{nm[li][:12]} {si:.2f}" if show_labels else None,
                )
            ntp = st.count("tp")
            t = f"{pipe}: {ntp}/{len(gtl)} TP in top {k}"
            if thr != 0.5:  # strict colouring: also give the IoU-0.5 count and the mean IoU
                st5, i5 = match(b, lab, gtb, gtl, 0.5, with_iou=True)
                t = f"{pipe}: TP {st5.count('tp')}@.5, {ntp}@{thr:g} / {len(gtl)}" + (
                    f", mIoU {np.mean(i5):.2f}" if i5 else ""
                )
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
) -> None:
    """Rows = images, columns = ground truth + one column per pipeline."""
    cols = 1 + len(pipes)
    fig, axes = plt.subplots(
        len(images), cols, figsize=(col_w * cols, col_w * 0.85 * len(images)), squeeze=False
    )
    for r, (ds, iid) in enumerate(images):
        panel(axes[r, 0], ds, iid, None, show_labels=show_labels, max_side=max_side)
        axes[r, 0].set_ylabel(f"{ds[:22]}\n{iid} ({DOMAINS[ds]})", fontsize=7)
        for c, p in enumerate(pipes, 1):
            panel(axes[r, c], ds, iid, p, n, show_labels, max_side, thr=thr)
    fig.tight_layout()
    plt.show()


def legend() -> None:
    md(
        f"Colours: <span style='color:{C_GT}'>**ground truth**</span>, "
        f"<span style='color:{C_TP}'>**true positive**</span> (same class, IoU ≥ 0.5), "
        f"<span style='color:{C_CLS}'>**right place, wrong class**</span>, "
        f"<span style='color:{C_FP}'>**false positive**</span>. Each pipeline shows its top-N boxes "
        "by score, N = number of ground-truth boxes (min 3, max 40)."
    )


def classes(ds: str, k: int = 40) -> None:
    nm = names(ds)
    md(
        f"**{ds}** ({DOMAINS[ds]}), {len(nm)} classes: "
        + ", ".join(f"`{x}`" for x in nm[:k])
        + (" …" if len(nm) > k else "")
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
    f = SOTA / "name_expansions" / f"{model}.json"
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
    return json.loads((SOTA / "lists" / f"{name}_test.json").read_text())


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


def show_png(rel: str, width: int = 700) -> None:
    """Embed an existing analysis figure, downscaled to JPEG."""
    import io

    from IPython.display import Image as IImage

    im = Image.open(SOTA / rel).convert("RGB")
    im.thumbnail((width, width * 2))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=70)
    display(IImage(data=buf.getvalue(), format="jpeg"))
