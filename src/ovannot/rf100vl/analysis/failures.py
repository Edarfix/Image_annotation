"""Failure modes of any set of pipelines on a fixed image subset (CPU; mini-test friendly).

Same machinery as ``analyse.py`` (oracles, TIDE-style errors at IoU 0.5), but restricted to the
images of a subset list (``{dataset: ["test/<id>", ...]}``) so that expensive pipelines run on
mini-tests (MLLMs, agents) can be compared with the detectors on exactly the same images.
Per pipeline it reports the mean over datasets of:
- mAP, AP50, AP75; oracle label / box / score / box+score (the pipeline's own boxes edited);
- TIDE counts per GT box: TPs, background FPs, wrong-class FPs, mislocalised FPs, duplicates,
  missed GTs; boxes per image vs GT per image;
- size ratio: median over images of (median linear size of the top-10 boxes) / (median GT size);
- recall of the GT at IoU 0.5 / 0.75 with the top-100 boxes, class-aware.

Usage:
  python -m ovannot.rf100vl.analysis.failures --images LIST.json --out OUT.json \
      name=fused/five name2=proposals/mllm_B_sonnet ...   (paths under cache/rf100vl/)
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from ovannot.rf100vl.analysis.analyse import oracles, tide
from ovannot.rf100vl.analysis.fasteval import (
    CACHE,
    GT,
    domains,
    evaluate,
    load_gt,
    load_pred,
    summary,
)


def subset_gt(gt: GT, keep: list[str]) -> GT:
    idx = [i for i, k in enumerate(gt.keys) if k in set(keep)]
    remap = -np.ones(len(gt.keys), dtype=np.int64)
    remap[idx] = np.arange(len(idx))
    m = remap[gt.img] >= 0
    return GT(
        keys=[gt.keys[i] for i in idx],
        names=gt.names,
        img=remap[gt.img[m]],
        cls=gt.cls[m],
        box=gt.box[m],
        wh=gt.wh[idx],
    )


def size_ratio(gt: GT, ev) -> float:
    rs = []
    for i in np.unique(gt.img):
        g = gt.box[gt.img == i]
        d = np.nonzero(ev.img == i)[0]
        if len(d) == 0 or len(g) == 0:
            continue
        top = d[np.argsort(-ev.score[d], kind="stable")[:10]]
        ds = np.sqrt(np.prod(np.maximum(ev.box[top, 2:], 1e-6), axis=1))
        gs = np.sqrt(np.prod(np.maximum(g[:, 2:], 1e-6), axis=1))
        rs.append(np.median(ds) / np.median(gs))
    return float(np.median(rs)) if rs else float("nan")


def recall(gt: GT, ev, K: int = 100) -> tuple[float, float]:
    from ovannot.rf100vl.analysis.fasteval import iou_xywh

    best = np.zeros(len(gt.img))
    for i in np.unique(gt.img):
        gi = np.nonzero(gt.img == i)[0]
        di = np.nonzero((ev.img == i) & (ev.rank < K))[0]
        if len(di) == 0:
            continue
        ious = iou_xywh(ev.box[di], gt.box[gi])
        same = ev.cls[di][:, None] == gt.cls[gi][None]
        best[gi] = np.where(same, ious, 0).max(0)
    n = max(len(best), 1)
    return float((best >= 0.5).sum() / n), float((best >= 0.75).sum() / n)


def work(task: tuple[str, str, str, list[str]]) -> tuple[str, str, dict]:
    name, rel, d, keep = task
    gt = subset_gt(load_gt(d), keep)
    ev = evaluate(gt, load_pred(CACHE / rel / d / "test.jsonl", gt))
    s = summary(ev)
    t = tide(gt, ev)
    o = oracles(gt, ev)
    r50, r75 = recall(gt, ev)
    n_gt = max(len(gt.img), 1)
    res = {
        "mAP": s["mAP"],
        "AP50": s["AP50"],
        "AP75": s["AP75"],
        "oracle_label": o["label"],
        "oracle_box": o["box"],
        "oracle_score": o["score"],
        "oracle_box+score": o["box+score"],
        "tp_per_gt": t["n_tp"] / n_gt,
        "bkg_per_gt": t["n_bkg"] / n_gt,
        "cls_per_gt": t["n_cls"] / n_gt,
        "loc_per_gt": t["n_loc"] / n_gt,
        "dupe_per_gt": t["n_dupe"] / n_gt,
        "miss_frac": t["n_miss"] / n_gt,
        "boxes_per_img": len(ev.img) / max(len(gt.keys), 1),
        "gt_per_img": len(gt.img) / max(len(gt.keys), 1),
        "size_ratio": size_ratio(gt, ev),
        "rec50_K100": r50,
        "rec75_K100": r75,
    }
    return name, d, res


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--images", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--jobs", type=int, default=16)
    p.add_argument("pipes", nargs="+", help="name=path under cache/rf100vl")
    a = p.parse_args()
    sub = json.loads(Path(a.images).read_text())
    pipes = dict(x.split("=", 1) for x in a.pipes)
    tasks = [(n, r, d, keep) for n, r in pipes.items() for d, keep in sorted(sub.items())]
    per: dict[str, dict[str, dict]] = {n: {} for n in pipes}
    with ProcessPoolExecutor(a.jobs) as ex:
        for n, d, res in ex.map(work, tasks, chunksize=4):
            per[n][d] = res
    dom = domains()
    out = {"images": a.images, "pipelines": pipes, "mean": {}, "per_domain": {}, "per_dataset": per}
    for n, rows in per.items():
        keys = next(iter(rows.values())).keys()
        out["mean"][n] = {k: float(np.nanmean([r[k] for r in rows.values()])) for k in keys}
        out["per_domain"][n] = {}
        for dm in sorted(set(dom.values())):
            ds = [d for d in rows if dom.get(d) == dm]
            if ds:
                out["per_domain"][n][dm] = {
                    k: float(np.nanmean([rows[d][k] for d in ds])) for k in keys
                }
    Path(a.out).write_text(json.dumps(out, indent=1))
    cols = ["mAP", "AP50", "oracle_label", "oracle_box", "oracle_score", "tp_per_gt",
            "bkg_per_gt", "cls_per_gt", "loc_per_gt", "miss_frac", "boxes_per_img",
            "size_ratio", "rec50_K100", "rec75_K100"]  # fmt: skip
    print("| pipeline | " + " | ".join(cols) + " |")
    print("|---" * (len(cols) + 1) + "|")
    for n in pipes:
        m = out["mean"][n]
        pct = {"mAP", "AP50", "oracle_label", "oracle_box", "oracle_score", "rec50_K100",
               "rec75_K100", "miss_frac"}  # fmt: skip
        vals = [f"{100 * m[c]:.1f}" if c in pct else f"{m[c]:.2f}" for c in cols]
        print(f"| {n} | " + " | ".join(vals) + " |")


if __name__ == "__main__":
    main()
