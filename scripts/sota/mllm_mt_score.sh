#!/usr/bin/env bash
# Workstream B scoring (CPU, login node): MLLM-alone predictions on the mini-test (mt5, mt2), each
# MLLM fused with `five` (WBF, five:5 + mllm:W at IoU 0.7; W = 1 fixed recipe from Qwen on dev,
# W = 5 calibrated for Claude on the dev pilot), references SAM 3 / five, distribution tables.
# `five` is read from cache/sota/fused/B_five_mt10 (its mt10 images, copied from fused/five) so
# that the fusion stays fast.
# Usage: bash scripts/sota/mllm_mt_score.sh "B_sonnet B_glmf ..." [mt5 mt2]
set -euo pipefail
cd "$(dirname "$0")"; source ../../research/rf100vl_sota/env.sh
PY=../../.venv-x86/bin/python; R=../../research/rf100vl_sota; P=../../cache/sota/proposals; F=../../cache/sota/fused
TAGS=$1; SETS=${2:-mt5 mt2}
for s in $SETS; do
  L=$R/lists/${s}_test.json; items=()
  for ref in "sam3 $P/sam3" "five $F/five"; do set -- $ref
    $PY evaluate.py --pred $2 --split test --images $L --name B_ref_$1 --out $R/results/B >/dev/null
    items+=("$1=$R/results/B/B_ref_$1_${s}_all_test.json"); done
  for t in $TAGS; do
    [[ -d $P/mllm_$t ]] || continue
    $PY evaluate.py --pred $P/mllm_$t --split test --images $L --name $t --out $R/results/B >/dev/null
    items+=("$t=$R/results/B/${t}_${s}_all_test.json")
    for w in 1 5; do
      out=$F/B_five_${t}_w$w
      [[ -f $out/.done ]] || { $PY fuse.py --src $F/B_five_mt10:5 --src $P/mllm_$t:$w --out $out --split test --group all --iou 0.7 >/dev/null; touch $out/.done; }
      $PY evaluate.py --pred $out --split test --images $L --name five+${t}_w$w --out $R/results/B >/dev/null
      items+=("five+${t}_w$w=$R/results/B/five+${t}_w${w}_${s}_all_test.json")
    done
  done
  echo "## $s"; $PY dist_report.py "${items[@]}" --out $R/results/B/summary_${s}.json
done
