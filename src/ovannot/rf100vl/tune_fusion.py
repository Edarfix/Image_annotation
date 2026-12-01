"""Tune the weights of a flat fusion of several sources on dev (CPU, cached boxes only).

The sources are those of ``pipelines/p10_fusion/sources.yaml``; their weight depends only on their
family (detector, mllm, finetuned), so the tuned values transfer to any set of sources (e.g. the
mini-test fusion that adds subscription MLLMs). Every grid point is a WBF of the dev caches
(``valid`` split of the 5 dev datasets, 472 images) scored with the frozen evaluation; the grid and
the best point are written to ``results/metrics/<name>_tuning_dev_valid.json``. The chosen values
are then copied by hand into ``variants.yaml`` (frozen) before any test run.

Usage (login node):
    python -m ovannot.rf100vl.tune_fusion --name all9 --sources sam3,sam3_mx,... \
        --w-mllm 0.2,0.5,1,2 --iou 0.55,0.7
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

from ovannot.rf100vl import common
from ovannot.rf100vl.evaluate import evaluate_dir, summarise
from ovannot.rf100vl.fusion import fuse_dirs
from ovannot.rf100vl.recipe import PIPELINES, FusionPlan, Runner


def main(argv: list[str] | None = None) -> int:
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
    res = {"name": args.name, "split": split, "datasets": datasets, "sources": names,
           "families": fam, "grid": grid, "best": best}  # fmt: skip
    out = common.METRICS / f"{args.name}_tuning_dev_valid.json"
    out.write_text(json.dumps(res, indent=1))
    print(f"best {best} -> {out.relative_to(common.ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
