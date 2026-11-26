"""Per-task usage summary of research/rf100vl_sota/{subscription,api}_usage.jsonl (CPU).

Usage: python3 scripts/sota/usage_summary.py [--who B] [--task-prefix "mllm_detect B_"]
Prints, per (task, model): calls / batches, input and output tokens (total and per image when
one line = one image), and $ (usd_equiv for subscriptions, usd for the paid API).
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

D = Path(__file__).resolve().parents[2] / "research/rf100vl_sota"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--who", default=None)
    p.add_argument("--task-prefix", default="")
    args = p.parse_args()
    for name, tin, tout, usd in [
        ("subscription_usage.jsonl", "input_tokens", "output_tokens", "usd_equiv"),
        ("api_usage.jsonl", "prompt_tokens", "completion_tokens", "usd"),
    ]:
        agg = defaultdict(lambda: [0, 0, 0, 0.0, 0])
        for line in (D / name).read_text().splitlines():
            r = json.loads(line)
            if args.who and r.get("who") != args.who:
                continue
            if not r.get("task", "").startswith(args.task_prefix):
                continue
            a = agg[(r["task"], r.get("model", "?"))]
            a[0] += 1
            a[1] += r.get(tin, 0)
            a[2] += r.get(tout, 0)
            a[3] += r.get(usd) or 0
            a[4] += 1 if r.get(usd) is None else 0
        print(f"## {name}\n| task | model | lines | in tok | out tok | in/line | out/line | $ |")
        print("|---|---|---:|---:|---:|---:|---:|---:|")
        for (task, model), (n, i, o, u, nu) in sorted(agg.items()):
            print(
                f"| {task} | {model} | {n} | {i} | {o} | {i / n:.0f} | {o / n:.0f} | "
                f"{u:.3f}{' (+' + str(nu) + ' n/a)' if nu else ''} |"
            )


if __name__ == "__main__":
    main()
