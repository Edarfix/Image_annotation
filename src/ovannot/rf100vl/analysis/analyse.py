"""Per-dataset limitation analyses of cached full-test predictions (CPU).

For every pipeline in ``fasteval.PIPELINES`` and every test dataset:
- base mAP / AP50 / AP75 and per-class AP;
- oracle edits, re-scored with the official protocol:
  label (box takes the class of its best-IoU GT, any class, if IoU >= 0.5),
  box (box snapped to its best same-class GT if IoU >= 0.5; box03: if IoU >= 0.3),
  score (TPs at IoU 0.5 ranked first: score 1+s, others s*1e-3), and their combinations;
- TIDE-style decomposition at IoU 0.5 (t_f 0.5, t_b 0.1): counts and dAP50 per error type;
- per-GT best IoU with the pipeline's top-K boxes per image, class-agnostic and same-class.

Usage: python -m ovannot.rf100vl.analysis.analyse [--jobs 24]
Writes cache/rf100vl/analysis/analyse.pkl (per-GT arrays, regenerable) and
results/analysis/per_dataset.json (all per-dataset numbers).
"""

from __future__ import annotations

import argparse
import json
import pickle
from multiprocessing import Pool

import numpy as np

from ovannot.rf100vl.analysis.fasteval import (
    CACHE,
    GT,
    OUT,
    PIPELINES,
    Evaluated,
    Pred,
    datasets,
    evaluate,
    iou_xywh,
    load_gt,
    load_pred,
    pipeline_path,
    precision_curve,
    summary,
)

KS = (10, 100, 500)
T_F, T_B = 0.5, 0.1
ERRORS = ("cls", "loc", "both", "dupe", "bkg", "miss")


def as_pred(ev: Evaluated, cls=None, box=None, score=None) -> Pred:
    return Pred(
        ev.img,
        ev.cls if cls is None else cls,
        ev.score if score is None else score,
        ev.box if box is None else box,
    )


def oracle_label(ev: Evaluated) -> np.ndarray:
    best = np.where(ev.iou_same >= ev.iou_other, ev.iou_same, ev.iou_other)
    arg = np.where(ev.iou_same >= ev.iou_other, ev.arg_same, ev.arg_other)
    return np.where((best >= T_F) & (arg >= 0), ev.gt.cls[np.maximum(arg, 0)], ev.cls)


def oracle_box(ev: Evaluated, thr: float = T_F) -> np.ndarray:
    snap = (ev.iou_same >= thr) & (ev.arg_same >= 0)
    box = ev.box.copy()
    box[snap] = ev.gt.box[ev.arg_same[snap]]
    return box


def oracle_score(ev: Evaluated) -> np.ndarray:
    s = np.clip(ev.score, 0, 1)
    return np.where(ev.tp[:, 0], 1 + s, s * 1e-3)


def oracles(gt: GT, ev: Evaluated) -> dict[str, float]:
    out = {"base": summary(ev)["mAP"]}
    ev_l = evaluate(gt, as_pred(ev, cls=oracle_label(ev)))
    ev_b = evaluate(gt, as_pred(ev, box=oracle_box(ev)))
    ev_lb = evaluate(gt, as_pred(ev_l, box=oracle_box(ev_l)))
    ev_b3 = evaluate(gt, as_pred(ev, box=oracle_box(ev, 0.3)))
    ev_lb3 = evaluate(gt, as_pred(ev_l, box=oracle_box(ev_l, 0.3)))
    out["label"] = summary(ev_l)["mAP"]
    out["box"] = summary(ev_b)["mAP"]
    out["box03"] = summary(ev_b3)["mAP"]
    out["label+box"] = summary(ev_lb)["mAP"]
    for k, e in (
        ("score", ev),
        ("label+score", ev_l),
        ("box+score", ev_b),
        ("all", ev_lb),
        ("all03", ev_lb3),
    ):
        out[k] = summary(evaluate(gt, as_pred(e, score=oracle_score(e))))["mAP"]
    out["AP50_base"] = summary(ev)["AP50"]
    out["AP50_label"] = summary(ev_l)["AP50"]
    return out


def tide(gt: GT, ev: Evaluated) -> dict:
    """TIDE-style main errors at IoU 0.5 on per-class TP/FP lists."""
    n_cls = len(gt.names)
    npig = np.bincount(gt.cls, minlength=n_cls)
    valid = npig[ev.cls] > 0  # FPs of classes without GT are not scored by COCO
    tp = ev.tp[:, 0]
    fp = valid & ~tp
    kind = np.full(len(ev.img), "", dtype=object)
    s, o = ev.iou_same, ev.iou_other
    kind[fp & (o >= T_F) & (s < T_F)] = "cls"
    kind[fp & (kind == "") & (s >= T_F)] = "dupe"
    kind[fp & (kind == "") & (s >= T_B)] = "loc"
    kind[fp & (kind == "") & (o >= T_B)] = "both"
    kind[fp & (kind == "")] = "bkg"
    targeted = np.zeros(len(gt.img), bool)
    targeted[ev.arg_other[kind == "cls"]] = True
    targeted[ev.arg_same[kind == "loc"]] = True
    missed = ~ev.gt_matched & ~targeted

    def ap50(cls, score, is_tp, n_gt) -> float:
        aps = []
        for c in np.nonzero(npig)[0]:
            m = cls == c
            if n_gt[c] <= 0:
                aps.append(0.0)
                continue
            aps.append(precision_curve(score[m], is_tp[m, None], int(n_gt[c]))[0].mean())
        return float(np.mean(aps)) if aps else 0.0

    keep = valid
    base = ap50(ev.cls[keep], ev.score[keep], tp[keep], npig)
    out = {"AP50": base, "n_tp": int(tp[valid].sum()), "n_gt": len(gt.img)}
    for e in ERRORS[:-1]:
        out[f"n_{e}"] = int((kind == e).sum())
    out["n_miss"] = int(missed.sum())
    order = np.argsort(-ev.score, kind="stable")
    for e in ERRORS[:-1]:
        cls, is_tp, drop = ev.cls.copy(), tp.copy(), kind == e
        if e in ("cls", "loc"):
            used = ev.gt_matched.copy()
            drop[:] = False
            for d in order[kind[order] == e]:
                g = ev.arg_other[d] if e == "cls" else ev.arg_same[d]
                if used[g]:
                    drop[d] = True
                else:
                    used[g] = True
                    cls[d], is_tp[d] = gt.cls[g], True
        k = valid & ~drop
        out[f"dAP_{e}"] = ap50(cls[k], ev.score[k], is_tp[k], npig) - base
    n_fix = npig - np.bincount(gt.cls[missed], minlength=n_cls)
    out["dAP_miss"] = ap50(ev.cls[keep], ev.score[keep], tp[keep], n_fix) - base
    k = valid & tp
    out["dAP_all_fp"] = ap50(ev.cls[k], ev.score[k], tp[k], npig) - base
    return out


def gt_best_iou(gt: GT, ev: Evaluated) -> tuple[np.ndarray, np.ndarray]:
    """(G, len(KS)) best IoU of each GT with the image's top-K boxes: any class, same class."""
    agn = np.zeros((len(gt.img), len(KS)))
    aware = np.zeros((len(gt.img), len(KS)))
    for i in np.unique(gt.img):
        gi = np.nonzero(gt.img == i)[0]
        di = np.nonzero(ev.img == i)[0]
        if len(di) == 0:
            continue
        ious = iou_xywh(ev.box[di], gt.box[gi])
        same = ev.cls[di][:, None] == gt.cls[gi][None]
        for k, K in enumerate(KS):
            top = ev.rank[di] < K
            if top.any():
                agn[gi, k] = ious[top].max(0)
                aware[gi, k] = np.where(same[top], ious[top], 0).max(0)
    return agn, aware


def work(args: tuple[str, str]) -> tuple[str, str, dict, dict]:
    name, d = args
    gt = load_gt(d)
    ev = evaluate(gt, load_pred(pipeline_path(name, d), gt))
    summ = summary(ev)
    agn, aware = gt_best_iou(gt, ev)
    res = {
        "mAP": summ["mAP"],
        "AP50": summ["AP50"],
        "AP75": summ["AP75"],
        "per_class_AP": {gt.names[c]: v for c, v in summ["per_class"].items()},
        "oracle": oracles(gt, ev),
        "tide": tide(gt, ev),
        "n_det": len(ev.img),
    }
    for k, K in enumerate(KS):
        for thr in (0.5, 0.75):
            res[f"rec_agn@{thr}_K{K}"] = float((agn[:, k] >= thr).mean()) if len(agn) else 0.0
            res[f"rec_cls@{thr}_K{K}"] = float((aware[:, k] >= thr).mean()) if len(agn) else 0.0
    return name, d, res, {"agn": agn.astype(np.float32), "aware": aware.astype(np.float32)}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--jobs", type=int, default=24)
    a = p.parse_args()
    tasks = [(n, d) for n in PIPELINES for d in datasets()]
    with Pool(a.jobs) as pool:
        res = pool.map(work, tasks, chunksize=1)
    per_dataset: dict = {n: {} for n in PIPELINES}
    arrays: dict = {n: {} for n in PIPELINES}
    for n, d, r, arr in res:
        per_dataset[n][d] = r
        arrays[n][d] = arr
    (CACHE / "analysis").mkdir(parents=True, exist_ok=True)
    with open(CACHE / "analysis/analyse.pkl", "wb") as f:
        pickle.dump(arrays, f)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "per_dataset.json").write_text(json.dumps(per_dataset, indent=1))
    for n in PIPELINES:
        v = per_dataset[n].values()
        o = {k: 100 * np.mean([r["oracle"][k] for r in v]) for k in next(iter(v))["oracle"]}
        print(n, " ".join(f"{k}={x:.2f}" for k, x in o.items()))


if __name__ == "__main__":
    main()
