#!/usr/bin/env bash
# Workstream B round 2 (CPU, login node): score MLLM proposal tags on dev (all 472 valid images, or
# --images LIST), alone and fused with `five` (fused/devA_five_mx:5 + mllm:W, WBF IoU 0.7, W in WS).
# Usage: bash scripts/sota/b2_dev_score.sh "TAG1 TAG2" [LIST.json|all] [WS="1 2 5"] [FIVE=dir]
set -euo pipefail
cd "$(dirname "$0")"; source ../../research/rf100vl_sota/env.sh
PY=../../.venv-x86/bin/python; R=../../research/rf100vl_sota; P=../../cache/sota/proposals; F=../../cache/sota/fused
TAGS=$1; L=${2:-all}; WS=${3:-1 2 5}; FIVE=${4:-$F/devA_five_mx}
IM=(); [[ $L != all ]] && IM=(--images $L)
for t in $TAGS; do
  $PY evaluate.py --pred $P/mllm_$t --split valid --group dev "${IM[@]}" --name $t --out $R/results/B 2>&1 | grep -o 'mAP.*AP50 [0-9.]*' | sed "s/^/$t alone: /"
  for w in $WS; do
    out=$F/devB2_$(basename $FIVE)_${t}_w$w
    $PY fuse.py --src $FIVE:5 --src $P/mllm_$t:$w --out $out --split valid --group dev --iou 0.7 >/dev/null
    $PY evaluate.py --pred $out --split valid --group dev "${IM[@]}" --name five+${t}_w$w --out $R/results/B 2>&1 | grep -o 'mAP.*AP50 [0-9.]*' | sed "s/^/five+$t w$w: /"
  done
done
