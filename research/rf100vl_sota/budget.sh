#!/usr/bin/env bash
# Budget of the 2026-11-19 brief (pipeline benchmark + limitations): GPU-hours of SLURM jobs whose
# name starts with "rfvl_" since 2026-11-19 (cap 200), and paid-API dollars from api_usage.jsonl
# entries dated >= 2026-11-19 (cap $200, hard max $400). Subscription usage (Claude, OpenAI) is
# summed from subscription_usage.jsonl (tokens; API-equivalent $ when the CLI reports it).
# Usage: bash research/rf100vl_sota/budget.sh
D=$(cd "$(dirname "$0")" && pwd)
sacct -u "$USER" -S 2026-11-19T00:00 -X -n -P --format=JobName,ElapsedRaw,AllocTRES | awk -F'|' '
$1 ~ /^rfvl_/ { g=0; if (match($3, /gres\/gpu[:a-z0-9]*=[0-9]+/)) { s=substr($3, RSTART, RLENGTH); sub(/.*=/, "", s); g=s }
  t += g * $2 / 3600; n++ }
END { printf "GPU-hours (rfvl_* jobs since 2026-11-19): %.2f / 200 over %d jobs\n", t, n }'
python3 - "$D" <<'PY'
import json, sys, pathlib
d = pathlib.Path(sys.argv[1])
usd = tin = tout = 0
for line in (d / "api_usage.jsonl").read_text().splitlines():
    r = json.loads(line)
    if r.get("date", "") >= "2026-11-19":
        usd += r.get("usd", 0); tin += r.get("prompt_tokens", 0); tout += r.get("completion_tokens", 0)
print(f"Paid API since 2026-11-19: ${usd:.2f} / $200 (hard max $400); {tin/1e6:.2f}M in, {tout/1e6:.2f}M out")
f = d / "subscription_usage.jsonl"
agg = {}
if f.exists():
    for line in f.read_text().splitlines():
        r = json.loads(line); k = r.get("model", "?")
        a = agg.setdefault(k, [0, 0, 0.0, 0])
        a[0] += r.get("input_tokens", 0); a[1] += r.get("output_tokens", 0); a[2] += r.get("usd_equiv", 0) or 0; a[3] += 1
for k, (i, o, u, n) in sorted(agg.items()):
    print(f"Subscription {k}: {n} calls, {i/1e6:.2f}M in (incl. cache), {o/1e6:.3f}M out, ~${u:.2f} API-equivalent")
PY
