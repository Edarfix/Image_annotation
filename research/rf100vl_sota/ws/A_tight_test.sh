#!/usr/bin/env bash
# Workstream A, 2026-11-21: apply the dev-frozen SAM 3 tightening to cached test predictions and score
# (full test when the input covers it, else mt5). T-mllm = lam .5 beta 1; T-fus = lam .5 beta 2.
# Usage (login node): bash research/rf100vl_sota/ws/A_tight_test.sh
set -euo pipefail
cd "$(dirname "$0")/../../../scripts/sota"
source ../../research/rf100vl_sota/env.sh
C=../../cache/sota; R=../../research/rf100vl_sota/results/A; MT5=../../research/rf100vl_sota/lists/mt5_test.json
run() {  # SRC_DIR TIGHT_TAG LAM BETA NAME FULL(0/1)
  local src=$1 tag=$2 lam=$3 beta=$4 name=$5 full=$6 out=$C/A/test_$5
  uv run python tighten_apply.py --pred $src --tight $C/tight/$tag --out $out --split test --group all --lam $lam --beta $beta > /dev/null
  uv run python evaluate.py --pred $src --split test --group all --images $MT5 --name A_base_$name --out $R | head -1
  uv run python evaluate.py --pred $out --split test --group all --images $MT5 --name A_tight_$name --out $R | head -1
  if [[ $full == 1 ]]; then
    uv run python evaluate.py --pred $src --split test --group all --name A_base_$name --out $R | head -1
    uv run python evaluate.py --pred $out --split test --group all --name A_tight_$name --out $R | head -1
  fi
}
run $C/proposals/mllm_q122 mllm_q122 0.5 1 mllm_q122 1 &
run $C/fused/five five 0.5 2 five 1 &
run $C/fused/five_mllmq122 five_mllmq122 0.5 2 five_mllmq122 1 &
wait
for m in sonnet opus gpt glmf ml4 q3vl30; do run $C/proposals/mllm_B_$m mllm_B_$m 0.5 1 mllm_B_$m 0 & done; wait
for f in B_five_B_sonnet_w5 B_five_B_opus_w5 B_five_B_gpt_w1 B_five_B_glmf_w1 B_five_B_ml4_w1 B_five_B_q3vl30_w1 B_five_q122_w1 B_five_mt10; do
  run $C/fused/$f $f 0.5 2 $f 0 & done; wait
