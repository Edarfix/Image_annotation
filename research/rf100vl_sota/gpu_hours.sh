#!/usr/bin/env bash
# GPU-hours used by this user's jobs since the start of the RF100-VL SOTA work (2026-10-31).
# Usage: research/rf100vl_sota/gpu_hours.sh [start date]
START=${1:-2026-10-31T00:00}
sacct -u "$USER" -S "$START" -X -n -P --format=JobID,ElapsedRaw,AllocTRES | awk -F'|' '
{ g=0; if (match($3, /gres\/gpu=[0-9]+/)) { g=substr($3, RSTART+9, RLENGTH-9) }
  t += g * $2 / 3600 }
END { printf "GPU-hours since start: %.2f / 200\n", t }'
