#!/usr/bin/env bash
# Workstream A, 2026-11-21: 4-way fusion (five:5 + q122:1 + ML4 v2:1 + GLM v2:1, IoU .7) with the three MLLM
# sources tightened + SAM-IoU rescored (T-mllm, lam .5 beta 1, dev-frozen), with and without the 122B
# verifier on five. Full test + mt5. Usage (login node): bash research/rf100vl_sota/ws/A_4way_test.sh
set -euo pipefail
cd "$(dirname "$0")/../../../scripts/sota"
source ../../research/rf100vl_sota/env.sh
C=../../cache/sota; P=$C/proposals; A=$C/A; R=../../research/rf100vl_sota/results; MT5=../../research/rf100vl_sota/lists/mt5_test.json
for t in mllm_B2_ml4_v2low mllm_B2_glm_v2; do
  [[ -d $A/test_$t ]] || uv run python tighten_apply.py --pred $P/$t --tight $C/tight/$t --out $A/test_$t --split test --group all --lam 0.5 --beta 1 > /dev/null
done
ev() { uv run python evaluate.py --pred $1 --split test --group all --name $2 --out $R | head -1
       uv run python evaluate.py --pred $1 --split test --group all --images $MT5 --name $2 --out $R | head -1; }
ev $A/test_mllm_B2_ml4_v2low zs_mllm_ml4v2_tight & ev $A/test_mllm_B2_glm_v2 zs_mllm_glmv2_tight &
for base in five five_q122; do
  uv run python fuse.py --src $C/fused/$base:5 --src $A/test_mllm_q122:1 --src $A/test_mllm_B2_ml4_v2low:1 \
    --src $A/test_mllm_B2_glm_v2:1 --out $A/${base}_4way_tight --iou 0.7 --split test --group all > /dev/null
  ev $A/${base}_4way_tight zs_${base}_4way_tight &
done
wait
