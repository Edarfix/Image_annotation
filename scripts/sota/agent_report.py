"""Summaries for the agent pipeline cards (workstream C): run statistics from records.jsonl and the
per-dataset distribution from an evaluate.py results JSON.

Usage:
  python scripts/sota/agent_report.py runs cache/sota/agent_c/<tag> [<tag dir> ...]
  python scripts/sota/agent_report.py dist research/rf100vl_sota/results/<name>.json [--ref X.json]
"""

from __future__ import annotations

import json
import statistics as st
import sys
from collections import Counter
from pathlib import Path


def q(xs: list[float]) -> str:
    xs = sorted(xs)
    if not xs:
        return "n/a"
    pick = [xs[round(p * (len(xs) - 1))] for p in (0, 0.1, 0.5, 0.9, 1)]
    return " / ".join(f"{v:.1f}" for v in pick)


def tokens_in(r: dict) -> int:
    u = r.get("usage", {})
    if "prompt_tokens" in u:
        return u["prompt_tokens"]
    if "cached_input_tokens" in u:  # codex: input_tokens already includes the cached part
        return u.get("input_tokens", 0)
    return sum(
        u.get(k, 0)
        for k in ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")
    )


def tokens_out(r: dict) -> int:
    u = r.get("usage", {})
    return u.get("output_tokens", u.get("completion_tokens", 0))


def runs(dirs: list[str]) -> None:
    for d in dirs:
        recs = [json.loads(x) for x in (Path(d) / "records.jsonl").read_text().splitlines() if x]
        n = len(recs)
        tin = [tokens_in(r) for r in recs]
        tout = [tokens_out(r) for r in recs]
        calls = [len(r.get("tool_calls", [])) for r in recs]
        cost = [r["cost_usd"] for r in recs if r.get("cost_usd") is not None]
        tools = Counter(
            t.split("__")[-1].split(".")[-1] for r in recs for t in r.get("tool_calls", [])
        )
        ndet = [len((r.get("submission") or {}).get("boxes", [])) for r in recs]
        wall = [r.get("wall_s", 0) for r in recs]
        print(f"== {d}: {n} images")
        print(
            f"  audit ok {sum(bool(r.get('audit_ok')) for r in recs)}/{n}; submitted "
            f"{sum(bool(r.get('submitted')) for r in recs)}/{n}; bad tools "
            f"{Counter(b for r in recs for b in r.get('bad', []))}"
        )
        print(
            f"  tokens in/image mean {st.mean(tin):.0f} (q {q(tin)}), out mean {st.mean(tout):.0f}; "
            f"total in {sum(tin)} out {sum(tout)}"
        )
        if cost:
            print(f"  API-equivalent $/image mean {st.mean(cost):.4f}, total {sum(cost):.2f}")
        print(f"  tool calls/image mean {st.mean(calls):.2f} (q {q(calls)}); by tool {dict(tools)}")
        print(
            f"  detections/image mean {st.mean(ndet):.1f} (q {q(ndet)}); wall s/image mean "
            f"{st.mean(wall):.0f} (q {q(wall)})"
        )
        sub = Counter(r.get("subtype") for r in recs if r.get("subtype"))
        if sub:
            print(f"  result subtypes {dict(sub)}")
        errs = Counter(e[:60] for r in recs for e in r.get("errors", []))
        if errs:
            print(f"  errors {dict(errs)}")


def dist(path: str, ref: str | None) -> None:
    res = json.loads(Path(path).read_text())
    per = {d: 100 * m["mAP"] for d, m in res["per_dataset"].items()}
    s = res["summary"]
    print(
        f"{Path(path).name}: mAP {s['mAP']:.2f} AP50 {s['AP50']:.2f} ({s['n_datasets']} datasets)"
    )
    print("  per domain: " + ", ".join(f"{k} {v:.1f}" for k, v in s["per_domain"].items()))
    print(f"  per-dataset mAP min/p10/median/p90/max: {q(list(per.values()))}")
    print(f"  datasets at < 1 mAP: {sum(v < 1 for v in per.values())}")
    srt = sorted(per.items(), key=lambda kv: kv[1])
    print("  worst 5: " + ", ".join(f"{d} {v:.1f}" for d, v in srt[:5]))
    print("  best 5: " + ", ".join(f"{d} {v:.1f}" for d, v in srt[-5:][::-1]))
    if ref:
        rp = {
            d: 100 * m["mAP"] for d, m in json.loads(Path(ref).read_text())["per_dataset"].items()
        }
        diff = {d: per[d] - rp[d] for d in per if d in rp}
        print(
            f"  vs {Path(ref).name}: better on {sum(v > 0.5 for v in diff.values())}, worse on "
            f"{sum(v < -0.5 for v in diff.values())}, delta q {q(list(diff.values()))}"
        )
        srt = sorted(diff.items(), key=lambda kv: kv[1])
        print("  largest losses: " + ", ".join(f"{d} {v:+.1f}" for d, v in srt[:5]))
        print("  largest gains: " + ", ".join(f"{d} {v:+.1f}" for d, v in srt[-5:][::-1]))


if __name__ == "__main__":
    if sys.argv[1] == "runs":
        runs(sys.argv[2:])
    else:
        ref = sys.argv[sys.argv.index("--ref") + 1] if "--ref" in sys.argv else None
        dist(sys.argv[2], ref)
