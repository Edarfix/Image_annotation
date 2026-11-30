"""Check fasteval against evaluate.py's per-dataset numbers (results/*_all_test.json).

Usage: python -m ovannot.rf100vl.analysis.validate [--jobs 16]
Writes results/analysis/validate.json.
"""

from __future__ import annotations

import argparse
import json
from multiprocessing import Pool

import numpy as np

from ovannot.rf100vl.analysis.fasteval import (
    OUT,
    ROOT,
    datasets,
    evaluate,
    load_gt,
    load_pred,
    pipeline_path,
    summary,
)

REF = {
    "sam3": "zs_sam3_all_test.json",
    "mmgdino_l": "zs_mmgdino_l_all_test.json",
    "five": "zs_five_all_test.json",
    "fs_bl_five": "fs_bl_five_all_test.json",
}


def one(args: tuple[str, str]) -> tuple[str, str, float]:
    name, d = args
    gt = load_gt(d)
    return name, d, summary(evaluate(gt, load_pred(pipeline_path(name, d), gt)))["mAP"]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--jobs", type=int, default=16)
    a = p.parse_args()
    tasks = [(n, d) for n in REF for d in datasets()]
    with Pool(a.jobs) as pool:
        res = pool.map(one, tasks, chunksize=1)
    out = {}
    for name, f in REF.items():
        ref = json.loads((ROOT / "results/metrics" / f).read_text())["per_dataset"]
        diffs = np.array([m - ref[d]["mAP"] for n, d, m in res if n == name])
        mine = np.mean([m for n, d, m in res if n == name]) * 100
        out[name] = {
            "fasteval_mAP": mine,
            "evaluate_py_mAP": 100 * np.mean([v["mAP"] for v in ref.values()]),
            "max_abs_diff_per_dataset": float(np.abs(diffs).max()),
        }
        print(name, out[name])
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "validate.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
