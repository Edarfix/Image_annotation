"""Aggregate the limitation analyses into summary JSON + plots (CPU, reads analyse.py outputs).

Inputs: results/analysis/per_dataset.json and cache/rf100vl/analysis/analyse.pkl
(from analyse.py), the test ground truth, results/*_all_test.json.
Outputs (results/analysis/): summary.json, datasets.json (per-dataset covariates),
classes.json (per-class table), and dist.png, oracles.png, tide.png, recall.png,
recall_vs_map.png, covariates.png, name_types.png. Prints markdown tables used in ANALYSIS.md.

Usage: python -m ovannot.rf100vl.analysis.limits
"""

from __future__ import annotations

import json
import pickle
import re
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ovannot.rf100vl.analysis.fasteval import (
    CACHE,
    OUT,
    ZS_RAW,
    datasets,
    domains,
    load_gt,
    load_pred,
    pipeline_path,
)
from ovannot.rf100vl.analysis.minitest import spearman

C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
MAIN = {"sam3": C[0], "mmgdino_l": C[3], "five": C[1], "fs_bl_five": C[2]}
LABEL = {
    "sam3": "SAM 3 (zs)",
    "mmgdino_l": "MM-GDINO-L (zs)",
    "five": "five (zs fusion)",
    "fs_bl_five": "fs_bl_five (10-shot)",
    "ft_l": "ft-MM-GDINO-L (10-shot)",
}
KS = (10, 100, 500)
plt.rcParams.update(
    {
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "font.size": 9,
    }
)


def name_type(n: str) -> str:
    """Heuristic type of a class name."""
    s = n.strip()
    letters = re.sub(r"[^A-Za-z]", "", s)
    toks = [t for t in re.split(r"[\s_\-/.]+", s) if t]
    if re.search(r"\d", s) and len(letters) <= 3:
        return "numeric/code"  # '11', 'L1-L2', '0', 'A1'
    if any(re.search(r"\d", t) for t in toks):
        return "word+number"  # 'Bamboo 1', 'disconnector2'
    if len(letters) <= 3 or (letters.isupper() and len(letters) <= 6):
        return "abbreviation"  # 'R', 'IDC', 'DIP', 'RBC'
    return "words"


def shapley(o: dict) -> dict:
    v = {
        (): o["base"],
        ("L",): o["label"],
        ("B",): o["box"],
        ("S",): o["score"],
        ("B", "L"): o["label+box"],
        ("L", "S"): o["label+score"],
        ("B", "S"): o["box+score"],
        ("B", "L", "S"): o["all"],
    }
    players = ("L", "B", "S")
    out = {}
    for i in players:
        rest = [p for p in players if p != i]
        k = lambda *xs: tuple(sorted(xs))  # noqa: E731
        out[i] = (
            (v[k(i)] - v[()]) / 3
            + (v[k(i, rest[0])] - v[k(rest[0])]) / 6
            + (v[k(i, rest[1])] - v[k(rest[1])]) / 6
            + (v[k(i, *rest)] - v[k(*rest)]) / 3
        )
    return out


def main() -> None:
    P = json.loads((OUT / "per_dataset.json").read_text())
    arrays = pickle.loads((CACHE / "analysis/analyse.pkl").read_bytes())
    ds, dom = datasets(), domains()
    S: dict = {}

    # ---- per-dataset covariates and per-class table
    D, CL = {}, []
    for d in ds:
        gt = load_gt(d)
        wh = gt.wh[gt.img]
        rel = np.sqrt(np.clip(gt.box[:, 2] * gt.box[:, 3], 0, None) / (wh[:, 0] * wh[:, 1]))
        n_img_with = len(np.unique(gt.img))
        present = np.unique(gt.cls)
        names = [gt.names[c] for c in present]
        types = [name_type(n) for n in names]
        heads = [re.split(r"[\s_\-]+", n.strip())[0].lower() for n in names]
        sib = [heads.count(h) > 1 for h in heads]
        u_agn = np.max([arrays[s][d]["agn"] for s in ZS_RAW], 0)
        u_cls = np.max([arrays[s][d]["aware"] for s in ZS_RAW], 0)
        pr = load_pred(pipeline_path("five", d), gt)
        top = np.zeros(len(pr.img), bool)  # five's top-10 boxes per image
        for i in np.unique(pr.img):
            m = np.nonzero(pr.img == i)[0]
            top[m[np.argsort(-pr.score[m], kind="stable")[:10]]] = True
        pw = gt.wh[pr.img[top]]
        prel = np.sqrt(np.clip(pr.box[top, 2] * pr.box[top, 3], 0, None) / (pw[:, 0] * pw[:, 1]))
        D[d] = {
            "domain": dom[d],
            "top10_size_ratio": float(np.median(prel) / max(np.median(rel), 1e-6))
            if top.any()
            else float("nan"),
            "n_images": len(gt.keys),
            "n_classes": len(present),
            "objs_per_image": len(gt.img) / max(n_img_with, 1),
            "median_rel_size": float(np.median(rel)),
            "frac_small": float(np.mean(gt.box[:, 2] * gt.box[:, 3] < 32**2)),
            "frac_code_names": float(np.mean([t != "words" for t in types])),
            "frac_sibling_names": float(np.mean(sib)),
            "union_rec_agn@0.5_K100": float((u_agn[:, 1] >= 0.5).mean()),
            "union_rec_cls@0.5_K100": float((u_cls[:, 1] >= 0.5).mean()),
            "union_rec_agn@0.5_K500": float((u_agn[:, 2] >= 0.5).mean()),
            "union_rec_cls@0.5_K500": float((u_cls[:, 2] >= 0.5).mean()),
            "union_rec_agn@0.75_K100": float((u_agn[:, 1] >= 0.75).mean()),
            "union_rec_agn@0.5_K10": float((u_agn[:, 0] >= 0.5).mean()),
            "union_rec_cls@0.5_K10": float((u_cls[:, 0] >= 0.5).mean()),
        }
        for p in ("sam3", "mmgdino_l", "five", "fs_bl_five", "ft_l"):
            D[d][f"mAP_{p}"] = P[p][d]["mAP"]
        D[d]["fs_gain"] = D[d]["mAP_fs_bl_five"] - D[d]["mAP_five"]
        for c, n, t, sb in zip(present, names, types, sib, strict=False):
            m = gt.cls == c
            CL.append(
                {
                    "dataset": d,
                    "domain": dom[d],
                    "class": n,
                    "type": t,
                    "sibling": sb,
                    "n_gt": int(m.sum()),
                    "AP_five": P["five"][d]["per_class_AP"].get(n, 0.0),
                    "AP_sam3": P["sam3"][d]["per_class_AP"].get(n, 0.0),
                    "AP_fs": P["fs_bl_five"][d]["per_class_AP"].get(n, 0.0),
                    "rec_agn": float((u_agn[m, 1] >= 0.5).mean()),
                    "rec_cls": float((u_cls[m, 1] >= 0.5).mean()),
                }
            )
    (OUT / "datasets.json").write_text(json.dumps(D, indent=1))
    (OUT / "classes.json").write_text(json.dumps(CL, indent=0))

    # ---- 1. recall ceilings
    rec = {}
    for p in [*ZS_RAW, "eff3", "five", "ft_l", "fs_bl_five"]:
        rec[p] = {
            k: 100 * np.mean([P[p][d][k] for d in ds]) for k in P[p][ds[0]] if k.startswith("rec_")
        }
    rec["union_zs_raw"] = {}
    for k, K in enumerate(KS):
        for thr in (0.5, 0.75):
            for kind, key in (("agn", "agn"), ("cls", "aware")):
                vals = [
                    (np.max([arrays[s][d][key][:, k] for s in ZS_RAW], 0) >= thr).mean() for d in ds
                ]
                rec["union_zs_raw"][f"rec_{kind}@{thr}_K{K}"] = 100 * float(np.mean(vals))
    S["recall"] = rec

    # ---- 2. oracles + Shapley attribution of the gap base -> all
    orc = {}
    for p in ("sam3", "mmgdino_l", "eff3", "five", "ft_l", "fs_bl_five"):
        o = {k: 100 * np.mean([P[p][d]["oracle"][k] for d in ds]) for k in P[p][ds[0]]["oracle"]}
        o["shapley"] = shapley(o)
        orc[p] = o
    S["oracle"] = orc

    # ---- 3. TIDE per pipeline, overall and per domain
    tide = {}
    errs = ("cls", "loc", "both", "dupe", "bkg", "miss")
    for p in ("sam3", "mmgdino_l", "five", "ft_l", "fs_bl_five"):
        t = {"all": {}, "domain": {}}
        for k in ["AP50", *[f"dAP_{e}" for e in errs], "dAP_all_fp"]:
            t["all"][k] = 100 * np.mean([P[p][d]["tide"][k] for d in ds])
        for e in errs:
            t["all"][f"n_{e}_per_gt"] = np.sum([P[p][d]["tide"][f"n_{e}"] for d in ds]) / np.sum(
                [P[p][d]["tide"]["n_gt"] for d in ds]
            )
        for g in sorted(set(dom.values())):
            dd = [d for d in ds if dom[d] == g]
            t["domain"][g] = {
                k: 100 * np.mean([P[p][d]["tide"][k] for d in dd])
                for k in ["AP50", *[f"dAP_{e}" for e in errs]]
            }
        tide[p] = t
    S["tide"] = tide

    # ---- 4. distribution + correlations
    dist = {}
    for p in ("sam3", "mmgdino_l", "five", "fs_bl_five"):
        x = 100 * np.array([D[d][f"mAP_{p}"] for d in ds])
        dist[p] = {
            "quantiles_0_10_25_50_75_90_100": np.percentile(
                x, [0, 10, 25, 50, 75, 90, 100]
            ).tolist(),
            "n_below_1": int((x < 1).sum()),
            "n_below_5": int((x < 5).sum()),
            "n_below_10": int((x < 10).sum()),
            "share_of_mean_from_top20": float(np.sort(x)[-20:].sum() / x.sum()),
        }
    S["distribution"] = dist
    covs = [
        "top10_size_ratio",
        "median_rel_size",
        "frac_small",
        "objs_per_image",
        "n_classes",
        "frac_code_names",
        "frac_sibling_names",
        "union_rec_agn@0.5_K100",
        "union_rec_cls@0.5_K100",
    ]
    S["spearman"] = {
        tgt: {c: spearman([D[d][tgt] for d in ds], [D[d][c] for d in ds]) for c in covs}
        for tgt in ("mAP_five", "mAP_sam3", "mAP_fs_bl_five", "fs_gain")
    }
    S["spearman"]["fs_gain"]["mAP_five"] = spearman(
        [D[d]["fs_gain"] for d in ds], [D[d]["mAP_five"] for d in ds]
    )
    by_dom = defaultdict(list)
    for d in ds:
        by_dom[dom[d]].append(d)
    S["domain"] = {
        g: {
            "n": len(dd),
            **{
                f"mAP_{p}": 100 * np.mean([D[d][f"mAP_{p}"] for d in dd])
                for p in ("sam3", "five", "fs_bl_five")
            },
            "union_rec_cls": 100 * np.mean([D[d]["union_rec_cls@0.5_K100"] for d in dd]),
        }
        for g, dd in sorted(by_dom.items())
    }
    # name types (class level)
    nt = {}
    for t in ("words", "abbreviation", "word+number", "numeric/code"):
        rows = [r for r in CL if r["type"] == t]
        nt[t] = {
            "n_classes": len(rows),
            "n_datasets": len({r["dataset"] for r in rows}),
            "AP_five": 100 * np.mean([r["AP_five"] for r in rows]),
            "AP_fs": 100 * np.mean([r["AP_fs"] for r in rows]),
            "rec_agn": 100 * np.mean([r["rec_agn"] for r in rows]),
            "rec_cls": 100 * np.mean([r["rec_cls"] for r in rows]),
        }
    for sb in (True, False):
        rows = [r for r in CL if r["sibling"] == sb and r["type"] == "words"]
        nt[f"words, sibling={sb}"] = {
            "n_classes": len(rows),
            "AP_five": 100 * np.mean([r["AP_five"] for r in rows]),
            "AP_fs": 100 * np.mean([r["AP_fs"] for r in rows]),
            "rec_agn": 100 * np.mean([r["rec_agn"] for r in rows]),
            "rec_cls": 100 * np.mean([r["rec_cls"] for r in rows]),
        }
    S["name_types"] = nt

    # ---- 5. where does the few-shot gain come from?
    def group_of(d: str, K: int = 100) -> str:
        if D[d][f"union_rec_agn@0.5_K{K}"] < 0.7:
            return "C: boxes not found (agn recall < 70%)"
        if D[d][f"union_rec_cls@0.5_K{K}"] < 0.7:
            return "B: boxes found, wrong names (agn >= 70%, cls < 70%)"
        return "A: boxes found and named (cls >= 70%)"

    total_gain = sum(D[d]["fs_gain"] for d in ds)
    groups = defaultdict(list)
    for d in ds:
        groups[group_of(d)].append(d)
    S["fs_gain_groups"] = {
        g: {
            "n": len(dd),
            "mAP_five": 100 * np.mean([D[d]["mAP_five"] for d in dd]),
            "mAP_fs_bl_five": 100 * np.mean([D[d]["mAP_fs_bl_five"] for d in dd]),
            "mean_gain": 100 * np.mean([D[d]["fs_gain"] for d in dd]),
            "share_of_total_gain": sum(D[d]["fs_gain"] for d in dd) / total_gain,
            "oracle_five_score": 100 * np.mean([P["five"][d]["oracle"]["score"] for d in dd]),
            "oracle_five_label": 100 * np.mean([P["five"][d]["oracle"]["label"] for d in dd]),
            "datasets": sorted(dd, key=lambda d: D[d]["mAP_five"]),
        }
        for g, dd in sorted(groups.items())
    }
    groups10 = defaultdict(list)
    for d in ds:
        groups10[group_of(d, 10)].append(d)
    S["fs_gain_groups_K10"] = {
        g: {
            "n": len(dd),
            "mAP_five": 100 * np.mean([D[d]["mAP_five"] for d in dd]),
            "mean_gain": 100 * np.mean([D[d]["fs_gain"] for d in dd]),
            "share_of_total_gain": sum(D[d]["fs_gain"] for d in dd) / total_gain,
        }
        for g, dd in sorted(groups10.items())
    }
    big = [d for d in ds if D[d]["top10_size_ratio"] > 2]
    rest = [d for d in ds if d not in big]
    S["size_mismatch"] = {
        "rule": "median linear size of five's top-10 boxes per image > 2x the median GT size",
        "n": len(big),
        "datasets": sorted(big, key=lambda d: D[d]["mAP_five"]),
        **{
            f"{k}_{tag}": 100 * np.mean([D[d][k] for d in dd])
            for k in ("mAP_five", "mAP_fs_bl_five", "fs_gain")
            for tag, dd in (("mismatch", big), ("rest", rest))
        },
    }
    # per-dataset decomposition of the zero-shot -> few-shot gap via oracles on `five`
    S["gap_vs_oracles"] = {
        "five_score_oracle_minus_base": orc["five"]["score"] - orc["five"]["base"],
        "five_label_oracle_minus_base": orc["five"]["label"] - orc["five"]["base"],
        "fs_minus_five": orc["fs_bl_five"]["base"] - orc["five"]["base"],
        "spearman_fs_gain_vs_five_score_oracle_gain": spearman(
            [D[d]["fs_gain"] for d in ds],
            [P["five"][d]["oracle"]["score"] - P["five"][d]["mAP"] for d in ds],
        ),
        "spearman_fs_gain_vs_five_label_oracle_gain": spearman(
            [D[d]["fs_gain"] for d in ds],
            [P["five"][d]["oracle"]["label"] - P["five"][d]["mAP"] for d in ds],
        ),
    }
    (OUT / "summary.json").write_text(json.dumps(S, indent=1, default=float))

    # ================= plots
    # dist.png
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.2))
    order = sorted(ds, key=lambda d: D[d]["mAP_five"])
    for p in ("sam3", "five", "fs_bl_five"):
        axs[0].plot(
            range(100),
            [100 * D[d][f"mAP_{p}"] for d in order],
            "o-",
            ms=3,
            lw=1.2,
            color=MAIN[p],
            label=LABEL[p],
        )
    axs[0].set_xlabel("dataset (sorted by `five` mAP)")
    axs[0].set_ylabel("mAP")
    axs[0].set_title("Per-dataset test mAP")
    axs[0].legend()
    bins = np.arange(0, 85, 5)
    for p in ("five", "fs_bl_five"):
        axs[1].hist(
            [100 * D[d][f"mAP_{p}"] for d in ds],
            bins=bins,
            alpha=0.6,
            color=MAIN[p],
            label=LABEL[p],
            edgecolor="white",
            linewidth=1,
        )
    axs[1].set_xlabel("mAP")
    axs[1].set_ylabel("# datasets")
    axs[1].set_title("Distribution over the 100 datasets")
    axs[1].legend()
    fig.tight_layout()
    fig.savefig(OUT / "dist.png", dpi=130)
    plt.close(fig)

    # oracles.png
    keys = ["base", "label", "box", "score", "label+box", "label+score", "box+score", "all"]
    fig, ax = plt.subplots(figsize=(11, 4.2))
    pl = ("sam3", "mmgdino_l", "five", "fs_bl_five")
    w = 0.2
    for i, p in enumerate(pl):
        ax.bar(
            np.arange(len(keys)) + (i - 1.5) * w,
            [orc[p][k] for k in keys],
            w * 0.9,
            color=MAIN[p],
            label=LABEL[p],
        )
    ax.set_xticks(range(len(keys)), keys)
    ax.set_ylabel("test mAP (100 datasets)")
    ax.set_title(
        "Oracle edits of each pipeline's own boxes (label: GT class if IoU>=0.5; box: snap to "
        "same-class GT if IoU>=0.5; score: TPs@0.5 first)"
    )
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "oracles.png", dpi=130)
    plt.close(fig)

    # tide.png
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.4), gridspec_kw={"width_ratios": [1, 1.4]})
    pl = ("sam3", "five", "ft_l", "fs_bl_five")
    cols = {"sam3": C[0], "five": C[1], "ft_l": C[4], "fs_bl_five": C[2]}
    for i, p in enumerate(pl):
        axs[0].bar(
            np.arange(len(errs)) + (i - 1.5) * w,
            [tide[p]["all"][f"dAP_{e}"] for e in errs],
            w * 0.9,
            color=cols[p],
            label=LABEL[p],
        )
    axs[0].set_xticks(range(len(errs)), errs)
    axs[0].set_ylabel("dAP50 when this error type is fixed")
    axs[0].set_title("TIDE-style main errors (IoU 0.5), mean over datasets")
    axs[0].legend(fontsize=8)
    doms = sorted(set(dom.values()))
    M = np.array([[tide["five"]["domain"][g][f"dAP_{e}"] for e in errs] for g in doms])
    im = axs[1].imshow(M, cmap="Blues", aspect="auto")
    for (r, c), v in np.ndenumerate(M):
        axs[1].text(
            c,
            r,
            f"{v:.1f}",
            ha="center",
            va="center",
            fontsize=8,
            color="white" if v > M.max() * 0.6 else "black",
        )
    axs[1].set_xticks(range(len(errs)), errs)
    axs[1].set_yticks(
        range(len(doms)), [f"{g} (AP50 {tide['five']['domain'][g]['AP50']:.0f})" for g in doms]
    )
    axs[1].grid(False)
    axs[1].set_title("`five`: dAP50 per error type and domain")
    fig.colorbar(im, ax=axs[1], shrink=0.8)
    fig.tight_layout()
    fig.savefig(OUT / "tide.png", dpi=130)
    plt.close(fig)

    # recall.png
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.2), sharey=True)
    pl = [*ZS_RAW, "five", "union_zs_raw", "fs_bl_five"]
    for ax, thr in zip(axs, (0.5, 0.75), strict=False):
        for j, (kind, col) in enumerate((("agn", C[0]), ("cls", C[1]))):
            for k, (K, a) in enumerate(zip(KS, (0.35, 0.65, 1.0), strict=False)):
                ax.bar(
                    np.arange(len(pl)) + (j - 0.5) * 0.4 + (k - 1) * 0.12,
                    [rec[p][f"rec_{kind}@{thr}_K{K}"] for p in pl],
                    0.11,
                    color=col,
                    alpha=a,
                    label=f"{'class-agnostic' if kind == 'agn' else 'same class'}, top-{K}/image",
                )
        ax.set_xticks(range(len(pl)), pl, rotation=25, ha="right")
        ax.set_title(f"GT recall at IoU {thr} (mean over datasets)")
    axs[0].set_ylabel("% of GT boxes covered")
    axs[0].legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(OUT / "recall.png", dpi=130)
    plt.close(fig)

    # recall_vs_map.png
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.6))
    x = [100 * D[d]["union_rec_cls@0.5_K100"] for d in ds]
    y = [100 * D[d]["mAP_five"] for d in ds]
    g = [100 * D[d]["fs_gain"] for d in ds]
    sc = axs[0].scatter(x, y, c=g, cmap="Blues", s=28, edgecolors="#555", linewidths=0.4)
    fig.colorbar(sc, ax=axs[0], label="few-shot gain (fs_bl_five - five)")
    for d in ds:
        if D[d]["mAP_five"] < 0.04 or D[d]["mAP_five"] > 0.6:
            axs[0].annotate(
                d[:18],
                (100 * D[d]["union_rec_cls@0.5_K100"], 100 * D[d]["mAP_five"]),
                fontsize=6,
                xytext=(3, 2),
                textcoords="offset points",
            )
    axs[0].set_xlabel("zero-shot union recall, same class, IoU 0.5, top-100/source")
    axs[0].set_ylabel("`five` mAP")
    axs[0].set_title("Boxes are there, mAP is not")
    axs[1].scatter(
        [100 * P["five"][d]["oracle"]["score"] - 100 * D[d]["mAP_five"] for d in ds],
        g,
        s=28,
        color=C[1],
        edgecolors="white",
        linewidths=0.6,
    )
    axs[1].set_xlabel("`five` gain from oracle re-scoring (perfect verifier)")
    axs[1].set_ylabel("few-shot gain (fs_bl_five - five)")
    axs[1].set_title(
        f"Few-shot gain vs verifier headroom (Spearman "
        f"{S['gap_vs_oracles']['spearman_fs_gain_vs_five_score_oracle_gain']:.2f})"
    )
    fig.tight_layout()
    fig.savefig(OUT / "recall_vs_map.png", dpi=130)
    plt.close(fig)

    # covariates.png
    fig, axs = plt.subplots(1, 4, figsize=(16, 3.8), sharey=True)
    dcol = {g: C[i] for i, g in enumerate(doms)}
    for ax, cov, lab, logx in zip(
        axs,
        ("median_rel_size", "objs_per_image", "n_classes", "frac_code_names"),
        (
            "median GT size (sqrt area / image area)",
            "objects per image",
            "# classes",
            "fraction of non-word class names",
        ),
        (True, True, True, False),
        strict=False,
    ):
        for gname in doms:
            dd = [d for d in ds if dom[d] == gname]
            ax.scatter(
                [D[d][cov] for d in dd],
                [100 * D[d]["mAP_five"] for d in dd],
                s=20,
                color=dcol[gname],
                label=gname,
                edgecolors="white",
                linewidths=0.5,
            )
        if logx:
            ax.set_xscale("log")
        ax.set_xlabel(lab)
        ax.set_title(f"Spearman {S['spearman']['mAP_five'][cov]:+.2f}")
    axs[0].set_ylabel("`five` mAP")
    axs[-1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "covariates.png", dpi=130)
    plt.close(fig)

    # name_types.png
    fig, ax = plt.subplots(figsize=(8, 3.8))
    tps = ["words", "abbreviation", "word+number", "numeric/code"]
    for i, (k, lab, col) in enumerate(
        (
            ("AP_five", "`five` AP (zs)", C[1]),
            ("AP_fs", "fs_bl_five AP (10-shot)", C[2]),
            ("rec_cls", "zs union recall same class", C[0]),
        )
    ):
        ax.bar(np.arange(4) + (i - 1) * 0.27, [nt[t][k] for t in tps], 0.25, color=col, label=lab)
    ax.set_xticks(range(4), [f"{t}\n({nt[t]['n_classes']} classes)" for t in tps])
    ax.set_ylabel("mean over classes")
    ax.set_title("By class-name type (heuristic)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "name_types.png", dpi=130)
    plt.close(fig)

    # ---- print markdown tables
    print("\n## oracles (mAP)")
    print("| pipeline | " + " | ".join(keys) + " | box03 | all03 | Shapley L / B / S |")
    for p, o in orc.items():
        sh = o["shapley"]
        print(
            f"| {p} | "
            + " | ".join(f"{o[k]:.1f}" for k in keys)
            + f" | {o['box03']:.1f} | {o['all03']:.1f} | "
            + f"{sh['L']:.1f} / {sh['B']:.1f} / {sh['S']:.1f} |"
        )
    print("\n## recall (%)")
    print(
        "| source | agn@.5 K10 | agn@.5 K100 | agn@.5 K500 | cls@.5 K10 | cls@.5 K100 "
        "| cls@.5 K500 | agn@.75 K100 | cls@.75 K100 |"
    )
    for p, r in rec.items():
        print(
            f"| {p} | "
            + " | ".join(
                f"{r[k]:.1f}"
                for k in (
                    "rec_agn@0.5_K10",
                    "rec_agn@0.5_K100",
                    "rec_agn@0.5_K500",
                    "rec_cls@0.5_K10",
                    "rec_cls@0.5_K100",
                    "rec_cls@0.5_K500",
                    "rec_agn@0.75_K100",
                    "rec_cls@0.75_K100",
                )
            )
            + " |"
        )
    print("\n## TIDE")
    print(
        "| pipeline | AP50 | "
        + " | ".join(f"dAP {e}" for e in errs)
        + " | dAP all FP | FP per GT: cls/loc/both/dupe/bkg |"
    )
    for p, t in tide.items():
        a = t["all"]
        print(
            f"| {p} | {a['AP50']:.1f} | "
            + " | ".join(f"{a['dAP_' + e]:.1f}" for e in errs)
            + f" | {a['dAP_all_fp']:.1f} | "
            + "/".join(f"{a[f'n_{e}_per_gt']:.1f}" for e in errs[:-1])
            + " |"
        )
    print("\n## distribution", json.dumps(dist, indent=0, default=float))
    print("\n## spearman", json.dumps(S["spearman"], indent=0, default=float))
    print("\n## domain", json.dumps(S["domain"], indent=0, default=float))
    print("\n## name types", json.dumps(nt, indent=0, default=float))
    print("\n## fs gain groups")
    for gname, v in S["fs_gain_groups"].items():
        print(
            gname,
            {
                k: (round(x, 2) if isinstance(x, float) else x)
                for k, x in v.items()
                if k != "datasets"
            },
        )
    print("K10 groups", S["fs_gain_groups_K10"])
    for gname, v in S["fs_gain_groups"].items():
        print(gname, v["datasets"][:40])
    print("size mismatch", S["size_mismatch"])
    print("\n## gap vs oracles", S["gap_vs_oracles"])


if __name__ == "__main__":
    main()
