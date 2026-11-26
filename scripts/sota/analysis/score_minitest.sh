#!/usr/bin/env bash
# Score every full-test pipeline on the mini-test lists with the official evaluate.py --images.
# Run from the repo root after `source research/rf100vl_sota/env.sh`. Extra "name:dir" pairs
# (dir under cache/sota) can be passed as arguments, e.g. mllm_x:proposals/mllm_x.
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=../../research/rf100vl_sota/analysis/minitest_results
mkdir -p "$OUT"
PIPES=(sam3:proposals/sam3 mmgdino_l:proposals/mmgdino_l mmgdino_b:proposals/mmgdino_b
  sam3_mx:proposals/sam3_mx mmgdino_l_mx:proposals/mmgdino_l_mx sam3_mx_self:fused/sam3_mx_self
  mmgdino_l_mx_self:fused/mmgdino_l_mx_self eff3:fused/eff3 five:fused/five
  ft_b:proposals/ft_mmgdino_b_v2 ft_l:proposals/ft_mmgdino_l_v2 fs_bl:fused/fs_bl_0.7
  fs_b_eff3:fused/fs_b_eff3_4 fs_bl_five:fused/fs_bl_five "$@")
for n in "${PIPES[@]}"; do for k in 2 5 10; do echo "${n%%:*} ${n#*:} $k"; done; done |
  xargs -P 21 -n 3 sh -c 'uv run python evaluate.py --pred ../../cache/sota/$1 --split test \
    --images ../../research/rf100vl_sota/lists/mt$2_test.json --name $0 --out '"$OUT"' >/dev/null'
