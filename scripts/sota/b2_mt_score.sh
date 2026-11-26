#!/usr/bin/env bash
# Workstream B round 2 (CPU): score frozen round-2 pipelines on a mini-test (default mt5).
# Usage: bash scripts/sota/b2_mt_score.sh ML4TAG [mt5|mt2]
set -euo pipefail
cd "$(dirname "$0")"; source ../../research/rf100vl_sota/env.sh
PY=../../.venv-x86/bin/python; R=../../research/rf100vl_sota; P=../../cache/sota/proposals; F=../../cache/sota/fused
T=$1; S=${2:-mt5}; L=$R/lists/${S}_test.json; FIVE=$F/B_five_mt10
ev() { $PY evaluate.py --pred $1 --split test --images $L --name $2 --out $R/results/B 2>&1 | grep -o 'mAP.*AP50 [0-9.]*' | sed "s/^/$2 [$S]: /"; }
ev $P/mllm_$T $T
declare -A REC=( [five_ml4]="$FIVE:5 $P/mllm_$T:1" [five_son5_ml4]="$FIVE:5 $P/mllm_B_sonnet:5 $P/mllm_$T:1"
                 [five_q122_ml4]="$FIVE:5 $P/mllm_q122:1 $P/mllm_$T:1" )
for k in five_ml4 five_son5_ml4 five_q122_ml4; do
  out=$F/B2mt_${k}_$T; src=(); for s in ${REC[$k]}; do src+=(--src $s); done
  $PY fuse.py "${src[@]}" --out $out --split test --group all --iou 0.7 >/dev/null
  ev $out B2_${k}_$T
done
