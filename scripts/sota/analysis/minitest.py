"""Mini-test validity: agreement of mt2 / mt5 / mt10 with the full test, and sampling noise.

1. Official numbers: ``scripts/sota/evaluate.py --images lists/mt{2,5,10}_test.json`` for every
   pipeline with full-test predictions (run separately, see ANALYSIS.md; outputs read from
   research/rf100vl_sota/analysis/minitest_results/). Checked equal to fasteval here.
2. Rank agreement (Spearman, Kendall) of the pipeline means on each list with the full test.
3. Sampling noise of the design: 1000 re-draws of n random test images per dataset (n = 2, 5,
   10, without replacement, all images if fewer); per draw the mean mAP over the 100 datasets of
   every pipeline (same draws for all, so differences are paired).

Usage: uv run python scripts/sota/analysis/minitest.py [--draws 1000] [--jobs 32]
Writes research/rf100vl_sota/analysis/minitest.json and minitest_*.png.
"""

from __future__ import annotations

import argparse
import json
from itertools import combinations
from multiprocessing import Pool

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from fasteval import (
    IOU_THRS,
    OUT,
    PIPELINES,
    REC_THRS,
    ROOT,
    datasets,
    evaluate,
    load_gt,
    load_pred,
    pipeline_path,
    precision_curve,
    summary,
)

SIZES = (2, 5, 10)
LISTS = {n: ROOT / f"research/rf100vl_sota/lists/mt{n}_test.json" for n in SIZES}
ZS = [p for p in PIPELINES if not p.startswith(("ft_", "fs_"))]


def ranks(x: np.ndarray) -> np.ndarray:
    o = np.argsort(x, kind="stable")
    r = np.empty(len(x))
    r[o] = np.arange(len(x))
    for v in np.unique(x):  # average ties
        m = x == v
        r[m] = r[m].mean()
    return r


def spearman(a, b) -> float:
    return float(np.corrcoef(ranks(np.asarray(a)), ranks(np.asarray(b)))[0, 1])


def kendall(a, b) -> float:
    a, b = np.asarray(a), np.asarray(b)
    s = [np.sign(a[i] - a[j]) * np.sign(b[i] - b[j]) for i, j in combinations(range(len(a)), 2)]
    return float(np.mean(s))


class Tables:
    """Per-class detections in image order, sliceable per image (fast subset mAP)."""

    def __init__(self, ev) -> None:
        n_img, n_cls = len(ev.gt.keys), len(ev.gt.names)
        self.ngt = np.zeros((n_img, n_cls), dtype=np.int64)
        np.add.at(self.ngt, (ev.gt.img, ev.gt.cls), 1)
        self.cls = {}
        for c in np.nonzero(self.ngt.sum(0))[0]:
            m = ev.cls == c
            img = ev.img[m]
            self.cls[c] = (np.searchsorted(img, np.arange(n_img + 1)), ev.score[m], ev.tp[m])

    def map(self, images: np.ndarray) -> float:
        images = np.sort(images)
        ngt = self.ngt[images].sum(0)
        qs = []
        for c in np.nonzero(ngt)[0]:
            bounds, s, tp = self.cls[c]
            idx = np.concatenate([np.arange(bounds[i], bounds[i + 1]) for i in images])
            if len(idx) == 0:
                qs.append(np.zeros((len(IOU_THRS), len(REC_THRS))))
            else:
                qs.append(precision_curve(s[idx], tp[idx], int(ngt[c])))
        return float(np.mean(qs)) if qs else 0.0


def work(args: tuple[str, int, list[str]]) -> tuple[str, dict]:
    d, n_draws, names = args
    gt = load_gt(d)
    n_img = len(gt.keys)
    rng = np.random.default_rng(abs(hash(("mt-boot", d))) % 2**32)
    draws = {
        n: [rng.choice(n_img, size=min(n, n_img), replace=False) for _ in range(n_draws)]
        for n in SIZES
    }
    lists = {n: json.loads(LISTS[n].read_text())[d] for n in SIZES}
    key = {k: i for i, k in enumerate(gt.keys)}
    out = {}
    for name in names:
        ev = evaluate(gt, load_pred(pipeline_path(name, d), gt))
        tab = Tables(ev)
        out[name] = {
            "full": summary(ev)["mAP"],
            "lists": {n: tab.map(np.array([key[k] for k in lists[n]])) for n in SIZES},
            "draws": {n: np.array([tab.map(x) for x in draws[n]]) for n in SIZES},
        }
    return d, out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--draws", type=int, default=1000)
    p.add_argument("--jobs", type=int, default=32)
    a = p.parse_args()
    names = list(PIPELINES)
    ds = datasets()
    with Pool(a.jobs) as pool:
        res = dict(pool.map(work, [(d, a.draws, names) for d in ds], chunksize=1))
    full = {n: 100 * np.mean([res[d][n]["full"] for d in ds]) for n in names}
    lists = {
        n: {k: 100 * np.mean([res[d][n]["lists"][k] for d in ds]) for k in SIZES} for n in names
    }
    draws = {
        n: {k: 100 * np.mean([res[d][n]["draws"][k] for d in ds], 0) for k in SIZES} for n in names
    }

    # official evaluate.py --images numbers, if present
    official = {}
    for n in names:
        for k in SIZES:
            f = OUT / "minitest_results" / f"{n}_mt{k}_all_test.json"
            if f.exists():
                official.setdefault(n, {})[k] = json.loads(f.read_text())["summary"]["mAP"]
    out = {
        "pipelines": names,
        "full_test": full,
        "minitest_lists": lists,
        "evaluate_py_minitest": official,
        "max_abs_diff_fasteval_vs_evaluate_py": max(
            (abs(official[n][k] - lists[n][k]) for n in official for k in official[n]),
            default=None,
        ),
        "rank_agreement": {},
        "noise": {},
    }
    for subset, pl in (("all", names), ("zero_shot", ZS)):
        f = [full[n] for n in pl]
        out["rank_agreement"][subset] = {
            f"mt{k}": {
                "spearman": spearman(f, [lists[n][k] for n in pl]),
                "kendall": kendall(f, [lists[n][k] for n in pl]),
            }
            for k in SIZES
        }
    pairs = [(x, y) for x, y in combinations(names, 2)]
    for k in SIZES:
        sd = {n: float(draws[n][k].std()) for n in names}
        bias = {n: float(draws[n][k].mean() - full[n]) for n in names}
        pd = {}
        for x, y in pairs:
            diff = draws[x][k] - draws[y][k]
            true = full[x] - full[y]
            pd[f"{x}|{y}"] = {
                "full_diff": true,
                "sd": float(diff.std()),
                "p_flip": float(np.mean(np.sign(diff) != np.sign(true))),
            }
        zs_pairs = [v for key, v in pd.items() if all(p in ZS for p in key.split("|"))]
        out["noise"][f"mt{k}"] = {
            "sd_of_mean": sd,
            "median_sd_of_mean": float(np.median(list(sd.values()))),
            "bias_vs_full": bias,
            "pairs": pd,
            "median_sd_paired_diff": float(np.median([v["sd"] for v in pd.values()])),
            "median_sd_paired_diff_zero_shot": float(np.median([v["sd"] for v in zs_pairs])),
            "pct95_halfwidth_paired_diff_zero_shot": float(
                1.96 * np.median([v["sd"] for v in zs_pairs])
            ),
        }
    (OUT / "minitest.json").write_text(json.dumps(out, indent=1))

    # plots: mini-test vs full test; paired-difference SD vs size; flip probability vs gap
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.6))
    ax = axs[0]
    for k, mk in zip(SIZES, ("o", "s", "^"), strict=False):
        ax.scatter(
            [full[n] for n in names], [lists[n][k] for n in names], marker=mk, label=f"mt{k}"
        )
    lim = [0, max(max(full.values()), max(v for n in names for v in lists[n].values())) + 3]
    ax.plot(lim, lim, color="grey", lw=0.8, ls="--")
    for n in names:
        ax.annotate(
            n, (full[n], lists[n][5]), fontsize=6, xytext=(3, -3), textcoords="offset points"
        )
    ax.set_xlabel("full-test mAP")
    ax.set_ylabel("mini-test mAP (fixed lists)")
    ax.set_title("Mini-test vs full test (14 pipelines)")
    ax.legend()
    ax = axs[1]
    for n in names:
        ax.plot(
            SIZES,
            [draws[n][k].std() for k in SIZES],
            color="tab:blue" if n in ZS else "tab:orange",
            alpha=0.5,
        )
    ax.plot(
        SIZES,
        [out["noise"][f"mt{k}"]["median_sd_paired_diff_zero_shot"] for k in SIZES],
        "k-o",
        label="paired diff, zero-shot pairs (median)",
    )
    ax.set_xlabel("images per dataset")
    ax.set_ylabel("SD over re-draws (mAP points)")
    ax.set_title("Sampling SD: mean (blue zs / orange fs), paired diff (black)")
    ax.legend(fontsize=8)
    ax = axs[2]
    for k, c in zip(SIZES, ("tab:red", "tab:green", "tab:blue"), strict=False):
        g = [abs(v["full_diff"]) for v in out["noise"][f"mt{k}"]["pairs"].values()]
        f = [v["p_flip"] for v in out["noise"][f"mt{k}"]["pairs"].values()]
        ax.scatter(g, f, s=8, color=c, label=f"mt{k}", alpha=0.7)
    ax.set_xscale("log")
    ax.set_xlabel("|full-test mAP difference| of a pipeline pair")
    ax.set_ylabel("P(ranking flips on a random mini-test)")
    ax.set_title("When does a mini-test difference mean something?")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "minitest.png", dpi=130)
    print(json.dumps({k: v for k, v in out.items() if k in ("rank_agreement",)}, indent=1))
    for k in SIZES:
        nz = out["noise"][f"mt{k}"]
        print(
            f"mt{k}: median SD of mean {nz['median_sd_of_mean']:.2f}, "
            f"paired diff zs {nz['median_sd_paired_diff_zero_shot']:.2f}"
        )


if __name__ == "__main__":
    main()
