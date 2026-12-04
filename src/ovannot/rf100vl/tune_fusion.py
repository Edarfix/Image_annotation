"""Tune the weights of a flat fusion of several sources on dev (CPU, cached boxes only).

The sources are those of ``configs/pipelines/p10_fusion/sources.yaml``; their weight depends only on
their family (detector, mllm, finetuned), so the tuned values transfer to any set of sources (e.g.
the mini-test fusion that adds subscription MLLMs). Every grid point is a WBF of the dev caches
(``valid`` split of the 5 dev datasets, 472 images) scored with the frozen evaluation; the grid and
the best point are written to ``results/metrics/<name>_tuning_dev_valid.json``. The chosen values
are then copied by hand into ``variants.yaml`` (frozen) before any test run.

Ablations (``ablate``): the studies of ``configs/pipelines/p10_fusion/ablations.yaml``
(leave-one-out, backward elimination on dev, one-shot test confirmation; or, for
``kind: efficient``, the best subset of cheap sources under a GPU cost cap), scored in memory from
the caches (nothing written but ``results/metrics/ablation/<study>_{dev_valid,all_test}.json``).

Usage (login node):
    python -m ovannot.rf100vl.tune_fusion --name all9 --sources sam3,sam3_mx,... \
        --w-mllm 0.2,0.5,1,2 --iou 0.55,0.7
    python -m ovannot.rf100vl.tune_fusion ablate zero_shot --stage dev   # then --stage test
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import yaml

from ovannot.rf100vl import common
from ovannot.rf100vl.common import read_predictions
from ovannot.rf100vl.evaluate import evaluate_dir, score_dataset, summarise
from ovannot.rf100vl.fusion import fuse_dirs, fuse_image
from ovannot.rf100vl.recipe import PIPELINES, FusionPlan, Runner, load_variants
from ovannot.rf100vl.rescore import rescore
from ovannot.rf100vl.tighten_apply import apply as apply_tight


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "ablate":
        return ablate_main(argv[1:])
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--name", required=True)
    p.add_argument("--pipeline", default="p10_fusion")
    p.add_argument("--sources", required=True, help="comma-separated source names")
    p.add_argument("--w-mllm", default="0.2,0.5,1,2", help="weights of mllm sources (detector 1)")
    p.add_argument("--iou", default="0.55,0.7")
    p.add_argument("--work", type=Path, default=common.WORKING_DIR / ".tmp/rfvl_tune")
    p.add_argument("--jobs", type=int, default=16)
    args = p.parse_args(argv)

    split, datasets = "valid", common.dataset_list("dev")
    plan = FusionPlan(PIPELINES / args.pipeline, split)
    names = args.sources.split(",")
    dirs = [plan.source(n) for n in names]
    runner = Runner(split, "dev", args.work / args.name, force=False, jobs=args.jobs)
    for step in plan.steps:  # self-fusion / tightening of the sources, into the work dir
        runner.run(step)
    fam = [plan.sources[n.partition("@")[0]]["family"] for n in names]
    grid = []
    for w, iou in itertools.product(
        [float(x) for x in args.w_mllm.split(",")], [float(x) for x in args.iou.split(",")]
    ):
        out = args.work / args.name / f"w{w}_iou{iou}"
        srcs = [(runner.src(d), w if f == "mllm" else 1.0) for d, f in zip(dirs, fam, strict=True)]
        fuse_dirs(srcs, out, split, datasets, "wbf", iou, jobs=args.jobs)
        s = summarise(evaluate_dir(out, split, datasets, jobs=args.jobs))
        grid.append(
            {"w_mllm": w, "w_detector": 1.0, "iou": iou, "mAP": s["mAP"], "AP50": s["AP50"]}
        )
        print(f"w_mllm {w} iou {iou}: dev mAP {s['mAP']:.2f} AP50 {s['AP50']:.2f}", flush=True)
    best = max(grid, key=lambda g: g["mAP"])
    res = {
        "name": args.name,
        "split": split,
        "datasets": datasets,
        "sources": names,
        "families": fam,
        "grid": grid,
        "best": best,
    }
    out = common.METRICS / f"{args.name}_tuning_dev_valid.json"
    out.write_text(json.dumps(res, indent=1))
    print(f"best {best} -> {out.relative_to(common.ROOT)}")
    return 0


# ---- in-memory scoring of many configurations (ablations) ----------------------------------
# A configuration is a variant spec (variants.yaml format) given in memory. Its steps (fuse,
# rescore, tighten) are compiled by FusionPlan and executed per dataset in memory; an intermediate
# output of a stored variant or source (e.g. fused/five) is read from the cache when it exists
# (`recipe p10_fusion --check` guarantees it matches its stored results), ablation outputs
# (prefix ``abl/``) are never written.


def _load_mem(rel: str, split: str, dataset: str, mem: dict) -> dict | None:
    if rel in mem:
        return mem[rel]
    f = common.cache_dir(rel) / dataset / f"{split}.jsonl"
    mem[rel] = read_predictions(f) if f.exists() else None
    return mem[rel]


def _run_mem(steps: list[dict], split: str, dataset: str, reuse: bool = True) -> dict:
    """Execute compiled fusion steps for one dataset in memory: ``{output dir: predictions}``."""
    mem: dict[str, dict | None] = {}
    for step in steps:
        ((kind, a),) = step.items()
        out = a.get("out")
        if kind == "evaluate" or out in mem:
            continue
        if reuse and not out.startswith("abl/"):
            f = common.cache_dir(out) / dataset / f"{split}.jsonl"
            if f.exists():
                mem[out] = read_predictions(f)
                continue
        if kind == "fuse":
            srcs = [s.rsplit(":", 1) for s in a["src"]]
            preds = [_load_mem(d, split, dataset, mem) for d, _ in srcs]
            if any(p is None for p in preds):
                mem[out] = None
                continue
            w = np.array([float(x) for _, x in srcs])
            ids = sorted(set().union(*preds))
            mem[out] = {
                i: {"image_id": i, **fuse_image([p.get(i) for p in preds], w, "wbf", a["iou"], 500)}
                for i in ids
            }
        elif kind == "rescore":
            pred = _load_mem(a["pred"], split, dataset, mem)
            ver = _load_mem(a["verify"], split, dataset, mem)
            mem[out] = (
                None
                if pred is None or ver is None
                else rescore(pred, ver, a["alpha"], a["p_rest"], a.get("combine", "geo"))
            )
        elif kind == "tighten":
            pred = _load_mem(a["pred"], split, dataset, mem)
            tight = _load_mem(a["tight"], split, dataset, mem) or {}
            mem[out] = (
                None
                if pred is None
                else {
                    k: apply_tight(
                        r,
                        tight.get(k),
                        a["lam"],
                        a.get("gate_iou", 0.0),
                        a.get("gate_sam", 0.0),
                        a.get("beta", 0.0),
                    )
                    for k, r in pred.items()
                }
            )
    return mem


def _score_mem_task(task: tuple) -> tuple[str, dict]:
    steps, targets, split, dataset, subset = task
    mem = _run_mem(steps, split, dataset)
    out = {}
    for name, d in targets.items():
        pred = mem.get(d)
        if pred is None:
            pred = _load_mem(d, split, dataset, mem)
        if pred is not None:
            images = subset.get(dataset) if subset else None
            out[name] = score_dataset(dataset, split, pred, images=images)
    return dataset, out


def score_configs(
    configs: dict[str, dict],
    split: str,
    datasets: list[str],
    pipeline: str = "p10_fusion",
    subset: dict[str, list[str]] | None = None,
    jobs: int = 16,
) -> dict[str, dict[str, dict]]:
    """``{config: {dataset: metrics}}`` of in-memory configurations (variant specs; a spec may
    name stored variants, sources and the other configurations). A dataset missing from one of a
    configuration's inputs is left out of that configuration (never scored 0)."""
    plan = FusionPlan(PIPELINES / pipeline, split, extra=configs)
    targets = {n: plan.variant(n) for n in configs}
    tasks = [(plan.steps, targets, split, d, subset) for d in datasets]
    if subset is not None:
        tasks = [t for t in tasks if t[3] in subset]
    per: dict[str, dict[str, dict]] = {n: {} for n in configs}
    with ProcessPoolExecutor(jobs) as pool:
        for d, res in pool.map(_score_mem_task, tasks):
            for n, m in res.items():
                per[n][d] = m
    return per


# ---- ablation studies (configs/pipelines/p10_fusion/ablations.yaml) -----------------------------
# A configuration is a set of components: detector sources (fused at equal weights, IoU 0.7),
# MLLM sources, "tight" (SAM 3 tightening of the MLLM boxes that have it) and "judge" (the
# cached crop verifier; its detectors are then fixed to the judged variant's). Structure: the
# detector fusion (judged or not) at weight ``w_det`` + every MLLM (and, under the judge, every
# other detector) at weight 1, WBF IoU 0.7. Rule of logs/question.txt Q8 d): backward elimination on
# dev, then a one-shot test confirmation (a component stays if removing it costs >= ``min_gain``
# mAP on the held-out datasets), then the final configuration is scored on dev and test.

ABLATIONS = PIPELINES / "p10_fusion" / "ablations.yaml"
ABL_DIR = common.METRICS / "ablation"
SCORE_STORE = common.CACHE / "ablation_scores"


def _key(comps) -> str:
    return "abl_" + "+".join(sorted(comps))


def build_config(study: dict, comps) -> tuple[str, dict]:
    """(name, {variant name: spec}) of one configuration of a study (helpers included)."""
    comps = set(comps)
    name = _key(comps)
    judge = study.get("judge")
    dets = [d for d in study["detectors"] if d in comps]
    mllms = [m for m in study.get("mllms", []) if m in comps]
    tight = "tight" in comps
    srcs = study["sources_yaml"]
    out: dict[str, dict] = {}
    top: dict[str, float] = {}
    extra_dets = dets
    if judge and "judge" in comps:
        top[judge["variant"]] = study.get("w_det", 5)
        extra_dets = [d for d in dets if d not in judge["detectors"]]
    elif len(dets) > 1:
        want = {d: 1 for d in dets}  # a stored equal-weight fusion of the same detectors
        same = [
            n
            for n, v in study["variants_yaml"].items()
            if v["src"] == want and not v.get("judge") and "iou" not in v
        ]
        if same:
            top[same[0]] = study.get("w_det", 5)
        else:
            out[name + "_det"] = {"src": {d: 1 for d in dets}, "out": f"abl/{name}_det"}
            top[name + "_det"] = study.get("w_det", 5)
        extra_dets = []
    elif dets:
        top[dets[0]] = study.get("w_det", 5)
        extra_dets = []
    for d in extra_dets:
        top[d] = 1
    for m in mllms:
        top[f"{m}@tight" if tight and srcs[m].get("tighten") else m] = 1
    if len(top) == 1:
        (k,) = top
        top = {k: 1}
    out[name] = {"src": top, "out": f"abl/{name}"}
    return name, out


def _removable(study: dict, comps: set) -> list[str]:
    judge = study.get("judge")
    res = []
    for c in sorted(comps):
        if judge and "judge" in comps and c in judge["detectors"]:
            continue  # fixed by the cached judge
        rest = comps - {c}
        if not rest & (set(study["detectors"]) | set(study.get("mllms", [])) | {"judge"}):
            continue
        res.append(c)
    return res


def _full(study: dict) -> set:
    comps = set(study["detectors"]) | set(study.get("mllms", []))
    if study.get("tight"):
        comps.add("tight")
    if study.get("judge"):
        comps.add("judge")
    return comps


def _normalise(study: dict, comps: set) -> frozenset:
    """Drop components without effect (tightening without a tightened MLLM)."""
    comps = set(comps)
    srcs = study["sources_yaml"]
    if "tight" in comps and not any(
        m in comps and srcs[m].get("tighten") for m in study.get("mllms", [])
    ):
        comps.discard("tight")
    return frozenset(comps)


class Scorer:
    """Scores configurations of a study on one split, each configuration once."""

    def __init__(
        self, study: dict, split: str, group: str, jobs: int, shard: tuple[int, int] | None = None
    ) -> None:
        self.study, self.split, self.jobs = study, split, jobs
        self.datasets = common.dataset_list(group)
        if shard is not None:
            self.datasets = self.datasets[shard[0] :: shard[1]]
        self.per: dict[frozenset, dict] = {}
        # per-dataset metrics of each configuration, so that shards (SLURM CPU jobs) and reruns
        # reuse each other's work: <store>/<config>/<dataset>.json
        self.store = SCORE_STORE / study["name"] / split

    def _stored(self, name: str) -> dict[str, dict]:
        d = self.store / name
        if not d.is_dir():
            return {}
        return {f.stem: json.loads(f.read_text()) for f in d.glob("*.json")}

    def score(self, many) -> None:
        todo = {}
        for comps in many:
            comps = _normalise(self.study, comps)
            if comps not in self.per:
                todo[comps] = build_config(self.study, comps)
        if not todo:
            return
        configs, have, missing = {}, {}, set()
        for _, (name, cfg) in todo.items():
            configs.update(cfg)
            have[name] = {d: m for d, m in self._stored(name).items() if d in self.datasets}
            missing |= set(self.datasets) - set(have[name])
        if missing:
            per = score_configs(configs, self.split, sorted(missing), jobs=self.jobs)
            for _, (name, _) in todo.items():
                out = self.store / name
                out.mkdir(parents=True, exist_ok=True)
                for d, m in per[name].items():
                    if d not in have[name]:
                        (out / f"{d}.json").write_text(json.dumps(m))
                        have[name][d] = m
        for comps, (name, _) in todo.items():
            self.per[comps] = {d: have[name][d] for d in self.datasets if d in have[name]}

    def summary(self, comps) -> dict:
        comps = _normalise(self.study, comps)
        self.score([comps])
        return summarise(self.per[comps])

    def row(self, comps) -> dict:
        comps = _normalise(self.study, comps)
        _, cfg = build_config(self.study, comps)
        return {
            "components": sorted(comps),
            "variants": cfg,
            "summary": self.summary(comps),
            "per_dataset": self.per[comps],
        }


def _metric(s: dict, split: str) -> float:
    """Dev: mAP over the 5 dev datasets; test: held-out mAP (95 datasets)."""
    return s["mAP"] if split == "valid" else s["mAP_heldout"]


def load_study(name: str) -> dict:
    spec = yaml.safe_load(ABLATIONS.read_text())
    study = dict(spec["studies"][name], name=name)
    study["sources_yaml"] = yaml.safe_load((PIPELINES / "p10_fusion/sources.yaml").read_text())[
        "sources"
    ]
    study["variants_yaml"] = load_variants(PIPELINES / "p10_fusion")
    study.setdefault("min_gain", spec.get("min_gain", 0.3))
    return study


def ablate_dev(name: str, jobs: int) -> dict:
    """Leave-one-out from the full configuration and backward elimination, on dev."""
    study = load_study(name)
    sc = Scorer(study, "valid", "dev", jobs)
    full = _normalise(study, _full(study))
    sc.score([full] + [full - {c} for c in _removable(study, set(full))])
    loo = {
        c: _metric(sc.summary(full), "valid") - _metric(sc.summary(full - {c}), "valid")
        for c in _removable(study, set(full))
    }
    cur, rounds = full, []
    while True:
        rem = _removable(study, set(cur))
        sc.score([cur] + [cur - {c} for c in rem])
        base = _metric(sc.summary(cur), "valid")
        delta = {c: base - _metric(sc.summary(_normalise(study, cur - {c})), "valid") for c in rem}
        rounds.append({"components": sorted(cur), "mAP": base, "delta": delta})
        print(
            f"[{name} dev] {base:.2f} {sorted(cur)}: "
            + ", ".join(f"{c} {v:+.2f}" for c, v in sorted(delta.items(), key=lambda x: x[1])),
            flush=True,
        )
        if not delta:
            break
        c = min(delta, key=delta.get)
        if delta[c] > 0:
            break
        cur = _normalise(study, cur - {c})
    res = {
        "study": name,
        "split": "valid",
        "group": "dev",
        "rule": "logs/question.txt Q8 d)",
        "full": sc.row(full),
        "loo_full": loo,
        "loo_rows": {c: sc.row(full - {c}) for c in loo},
        "elimination": rounds,
        "selected": sc.row(cur),
    }
    ABL_DIR.mkdir(parents=True, exist_ok=True)
    out = ABL_DIR / f"{name}_dev_valid.json"
    out.write_text(json.dumps(res, indent=1))
    print(f"selected on dev: {sorted(cur)} -> {out.relative_to(common.ROOT)}")
    return res


def ablate_test(name: str, jobs: int, shard: tuple[int, int] | None = None) -> dict:
    """One-shot test confirmation of the dev selection (held-out datasets), then the final
    configuration on dev and test. Also the leave-one-out of the full configuration on test,
    reported as information only."""
    study = load_study(name)
    dev = json.loads((ABL_DIR / f"{name}_dev_valid.json").read_text())
    sel = frozenset(dev["selected"]["components"])
    full = frozenset(dev["full"]["components"])
    sc = Scorer(study, "test", "all", jobs, shard)
    rem = _removable(study, set(sel))
    sc.score([sel] + [sel - {c} for c in rem] + [full] + [full - {c} for c in dev["loo_full"]])
    if shard is not None:
        print(f"[{name} test] shard {shard[0]}/{shard[1]} scored ({len(sc.datasets)} datasets)")
        return {}
    base = _metric(sc.summary(sel), "test")
    delta = {c: base - _metric(sc.summary(_normalise(study, sel - {c})), "test") for c in rem}
    drop = {c for c, v in delta.items() if v < study["min_gain"]}
    final = _normalise(study, sel - drop)
    sc.score([final])
    dsc = Scorer(study, "valid", "dev", jobs)
    final_dev = dsc.row(final)
    full_t = _metric(sc.summary(full), "test")
    loo_test = {
        c: full_t - _metric(sc.summary(_normalise(study, full - {c})), "test")
        for c in dev["loo_full"]
    }
    res = {
        "study": name,
        "split": "test",
        "group": "all",
        "rule": "logs/question.txt Q8 d)",
        "min_gain": study["min_gain"],
        "selected_dev": sorted(sel),
        "confirm_delta_heldout": delta,
        "dropped": sorted(drop),
        "selected": sc.row(sel),
        "final": sc.row(final),
        "final_dev": final_dev,
        "full": sc.row(full),
        "loo_full_heldout": loo_test,
        "loo_rows": {c: sc.row(_normalise(study, full - {c})) for c in dev["loo_full"]},
    }
    out = ABL_DIR / f"{name}_all_test.json"
    out.write_text(json.dumps(res, indent=1))
    fs = res["final"]["summary"]
    print(
        f"[{name} test] selected {base:.2f} held-out; deltas "
        + ", ".join(f"{c} {v:+.2f}" for c, v in delta.items())
        + f"; dropped {sorted(drop)}; final {sorted(final)}: test {fs['mAP']:.2f} "
        f"(held-out {fs['mAP_heldout']:.2f}), dev {final_dev['summary']['mAP']:.2f} -> {out}"
    )
    return res


def _cost(study: dict, comps) -> float:
    srcs = study["sources_yaml"]
    return sum(
        float(srcs[c].get("cost", {}).get("gpu_s_per_image", float("inf")))
        for c in comps
        if c in srcs
    )


def efficient_dev(name: str, jobs: int) -> dict:
    """Every subset of the study's cheap sources under the cost cap, on dev; the best is kept."""
    study = load_study(name)
    pool = list(study["detectors"]) + list(study.get("mllms", []))
    subsets = [
        frozenset(s)
        for k in range(1, len(pool) + 1)
        for s in itertools.combinations(pool, k)
        if set(s) & set(study["detectors"]) and _cost(study, s) <= study["max_gpu_s"] + 1e-9
    ]
    sc = Scorer(study, "valid", "dev", jobs)
    sc.score(subsets)
    rows = sorted(
        (
            {
                "components": sorted(s),
                "gpu_s_per_image": round(_cost(study, s), 3),
                **{k: sc.summary(s)[k] for k in ("mAP", "AP50")},
            }
            for s in subsets
        ),
        key=lambda r: -r["mAP"],
    )
    best = frozenset(rows[0]["components"])
    res = {
        "study": name,
        "split": "valid",
        "group": "dev",
        "max_gpu_s": study["max_gpu_s"],
        "grid": rows,
        "selected": sc.row(best),
    }
    ABL_DIR.mkdir(parents=True, exist_ok=True)
    out = ABL_DIR / f"{name}_dev_valid.json"
    out.write_text(json.dumps(res, indent=1))
    for r in rows:
        print(f"[{name} dev] {r['mAP']:.2f} {r['gpu_s_per_image']:.3f} GPU-s {r['components']}")
    return res


def efficient_test(name: str, jobs: int, shard: tuple[int, int] | None = None) -> dict:
    study = load_study(name)
    dev = json.loads((ABL_DIR / f"{name}_dev_valid.json").read_text())
    best = frozenset(dev["selected"]["components"])
    sc = Scorer(study, "test", "all", jobs, shard)
    if shard is not None:
        sc.score([best])
        print(f"[{name} test] shard {shard[0]}/{shard[1]} scored ({len(sc.datasets)} datasets)")
        return {}
    res = {
        "study": name,
        "split": "test",
        "group": "all",
        "selected_dev": sorted(best),
        "final": sc.row(best),
        "gpu_s_per_image": _cost(study, best),
    }
    out = ABL_DIR / f"{name}_all_test.json"
    out.write_text(json.dumps(res, indent=1))
    print(f"[{name} test] {sorted(best)}: {res['final']['summary']['mAP']:.2f} -> {out}")
    return res


def ablate_main(argv: list[str]) -> int:
    p = argparse.ArgumentParser(prog="tune_fusion ablate")
    p.add_argument("study", help="a study of configs/pipelines/p10_fusion/ablations.yaml")
    p.add_argument("--stage", choices=["dev", "test"], required=True)
    p.add_argument("--jobs", type=int, default=32)
    p.add_argument(
        "--shard", help="i/n: only score the test configurations on datasets i::n (no result)"
    )
    args = p.parse_args(argv)
    kind = load_study(args.study).get("kind", "ablation")
    fn = {
        ("ablation", "dev"): ablate_dev,
        ("ablation", "test"): ablate_test,
        ("efficient", "dev"): efficient_dev,
        ("efficient", "test"): efficient_test,
    }
    if args.shard:
        i, n = map(int, args.shard.split("/"))
        fn[(kind, args.stage)](args.study, args.jobs, shard=(i, n))
    else:
        fn[(kind, args.stage)](args.study, args.jobs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
