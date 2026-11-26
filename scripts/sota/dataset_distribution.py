"""Distribution of per-dataset mAP over the datasets of one or more ``evaluate.py`` results JSON
(section 10 of the pipeline cards): quantiles, datasets at ~0, best and worst datasets.

Usage: python scripts/sota/dataset_distribution.py RESULTS.json [RESULTS2.json ...]
       [--k 5] [--zero 0.01] [--markdown]
Prints, per file: n, mean, min / p10 / p25 / median / p75 / p90 / max of per-dataset mAP (in %),
how many datasets are below ``--zero`` (mAP in %), and the ``--k`` best and worst datasets.
With two or more files (the first = the pipeline, the others = references) it also prints, for
each reference, the per-dataset difference first - reference (same datasets only): quantiles of
the difference and how many datasets the pipeline wins / loses.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

QS = [("min", 0.0), ("p10", 0.1), ("p25", 0.25), ("median", 0.5), ("p75", 0.75), ("p90", 0.9)]
QS.append(("max", 1.0))


def quantile(xs: list[float], q: float) -> float:
    """Linear interpolation between order statistics (numpy's default)."""
    s = sorted(xs)
    pos = q * (len(s) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def per_dataset(path: Path) -> dict[str, float]:
    d = json.loads(path.read_text())
    return {k: 100 * v["mAP"] for k, v in d["per_dataset"].items()}


def describe(name: str, vals: dict[str, float], k: int, zero: float | None, md: bool) -> None:
    xs = list(vals.values())
    qs = {lab: quantile(xs, q) for lab, q in QS}
    n0 = sum(x < zero for x in xs) if zero is not None else None
    z = f"# < {zero}" if zero is not None else ""
    ranked = sorted(vals.items(), key=lambda kv: kv[1])
    worst = ", ".join(f"{d} {v:.1f}" for d, v in ranked[:k])
    best = ", ".join(f"{d} {v:.1f}" for d, v in ranked[::-1][:k])
    if md:
        print(f"**{name}** (n = {len(xs)}, mean {sum(xs) / len(xs):.2f})\n")
        print("| " + " | ".join(lab for lab, _ in QS) + (f" | {z} |" if z else " |"))
        print("|" + "---:|" * (len(QS) + bool(z)))
        print("| " + " | ".join(f"{qs[lab]:.1f}" for lab, _ in QS) + (f" | {n0} |" if z else " |"))
        print()
        print(f"- best {k}: {best}\n- worst {k}: {worst}\n")
    else:
        print(f"{name}: n={len(xs)} mean={sum(xs) / len(xs):.2f}")
        tail = f"  n<{zero}={n0}" if zero is not None else ""
        print("  " + "  ".join(f"{lab}={qs[lab]:.1f}" for lab, _ in QS) + tail)
        print(f"  best:  {best}\n  worst: {worst}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("results", nargs="+", type=Path)
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--zero", type=float, default=0.01, help="mAP (in %%) counted as ~0")
    p.add_argument("--markdown", action="store_true")
    args = p.parse_args()
    data = [(r.stem, per_dataset(r)) for r in args.results]
    for name, vals in data:
        describe(name, vals, args.k, args.zero, args.markdown)
    main_name, main_vals = data[0]
    for name, vals in data[1:]:
        common = sorted(set(main_vals) & set(vals))
        diff = {d: main_vals[d] - vals[d] for d in common}
        up = sum(v > 0.05 for v in diff.values())
        down = sum(v < -0.05 for v in diff.values())
        print(
            f"\n{main_name} - {name} on {len(common)} datasets: {main_name} better on {up}, "
            f"worse on {down} (|diff| > 0.05)"
        )
        describe(f"diff {main_name} - {name}", diff, args.k, None, args.markdown)


if __name__ == "__main__":
    main()
