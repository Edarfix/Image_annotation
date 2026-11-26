"""Score the verifier benchmark of claude_sample.py (CPU): sub-agent answers vs Qwen3.5-122B.

Usage: python3 scripts/sota/claude_score.py   (reads research/rf100vl_sota/claude_bench/)
For each verifier: accuracy of yes/no (Qwen: P(yes) >= 0.5), ROC AUC of P(yes) for telling true
from false candidate boxes, and the same per dataset. Writes claude_bench/scores.json.
"""

from __future__ import annotations

import json
from pathlib import Path

B = Path(__file__).resolve().parents[2] / "research" / "rf100vl_sota" / "claude_bench"


def auc(pos: list[float], neg: list[float]) -> float:
    """P(score of a random true box > score of a random false box), ties count half."""
    if not pos or not neg:
        return float("nan")
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


def scores(name: str, p: dict[int, float], yes: dict[int, bool], truth: list[dict]) -> dict:
    rows = [t for t in truth if t["id"] in p]
    out = {
        "n": len(rows),
        "accuracy": sum(yes[t["id"]] == t["true_positive"] for t in rows) / len(rows),
        "auc": auc([p[t["id"]] for t in rows if t["true_positive"]], [p[t["id"]] for t in rows if not t["true_positive"]]),
        "yes_rate": sum(yes[t["id"]] for t in rows) / len(rows),
        "per_dataset": {},
    }
    for ds in sorted({t["dataset"] for t in rows}):
        r = [t for t in rows if t["dataset"] == ds]
        out["per_dataset"][ds] = {
            "n": len(r),
            "accuracy": round(sum(yes[t["id"]] == t["true_positive"] for t in r) / len(r), 3),
            "auc": round(auc([p[t["id"]] for t in r if t["true_positive"]], [p[t["id"]] for t in r if not t["true_positive"]]), 3),
        }
    print(f"{name:14s} n={out['n']} acc={out['accuracy']:.3f} AUC={out['auc']:.3f} yes-rate={out['yes_rate']:.2f}  "
          + "  ".join(f"{ds[:12]}:{v['accuracy']:.2f}/{v['auc']:.2f}" for ds, v in out["per_dataset"].items()))
    return out


def main() -> None:
    truth = json.loads((B / "truth.json").read_text())
    res = {}
    q = {t["id"]: t["qwen122_p_yes"] for t in truth}
    res["qwen3.5-122b"] = scores("qwen3.5-122b", q, {i: v >= 0.5 for i, v in q.items()}, truth)
    for f in sorted(B.glob("answers_*.json")):
        ans = {a["id"]: a for a in json.loads(f.read_text())}
        name = f.stem.split("_", 1)[1]
        res[name] = scores(
            name,
            {i: float(a["p_yes"]) for i, a in ans.items()},
            {i: a["answer"].strip().lower() == "yes" for i, a in ans.items()},
            truth,
        )
    (B / "scores.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
