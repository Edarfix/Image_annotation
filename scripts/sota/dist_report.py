"""Distribution over datasets of ``evaluate.py`` results (CPU): mean mAP / AP50, per-domain mAP,
quantiles of per-dataset mAP (min / p10 / median / p90 / max), datasets at ~0 (mAP < 1), best
and worst 5. Prints markdown and, with --out, writes the numbers as JSON.

Usage: python3 scripts/sota/dist_report.py NAME=results/x_mt5_all_test.json ... [--out F.json]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def summary(path: Path) -> dict:
    d = json.loads(path.read_text())
    per = {k: 100 * v["mAP"] for k, v in d["per_dataset"].items()}
    vals = np.array(list(per.values()))
    order = sorted(per, key=per.get)
    q = np.percentile(vals, [0, 10, 50, 90, 100])
    return {
        "file": str(path),
        "n_datasets": len(per),
        "mAP": d["summary"]["mAP"],
        "AP50": d["summary"]["AP50"],
        "per_domain": d["summary"]["per_domain"],
        "quantiles": dict(
            zip(["min", "p10", "median", "p90", "max"], q.round(2).tolist(), strict=True)
        ),
        "n_zero": int((vals < 1).sum()),
        "worst5": {k: round(per[k], 2) for k in order[:5]},
        "best5": {k: round(per[k], 2) for k in order[::-1][:5]},
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("items", nargs="+", help="NAME=results.json")
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()
    rows = {it.split("=", 1)[0]: summary(Path(it.split("=", 1)[1])) for it in args.items}
    doms = sorted({k for r in rows.values() for k in r["per_domain"]})
    print("| Pipeline | mAP | AP50 | " + " | ".join(doms) + " |")
    print("|---|---:|---:|" + "---:|" * len(doms))
    for n, r in rows.items():
        dom = " | ".join(f"{r['per_domain'].get(k, float('nan')):.1f}" for k in doms)
        print(f"| {n} | {r['mAP']:.2f} | {r['AP50']:.2f} | {dom} |")
    print("\n| Pipeline | min | p10 | median | p90 | max | # mAP<1 |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for n, r in rows.items():
        q = r["quantiles"]
        print(
            f"| {n} | {q['min']:.1f} | {q['p10']:.1f} | {q['median']:.1f} | {q['p90']:.1f} | "
            f"{q['max']:.1f} | {r['n_zero']} |"
        )
    if args.out:
        args.out.write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
