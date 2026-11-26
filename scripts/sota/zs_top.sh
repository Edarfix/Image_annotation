#!/usr/bin/env bash
# Zero-shot "top" pipeline, CPU part (login node): fuse cached proposals, then rescore with the
# verifier's P(yes) and evaluate. Settings frozen on the dev subset on 2026-10-31
# (research/rf100vl_sota/LOG.md). GPU parts, run before this:
#   propose.sbatch sam3 / mmgdino_l / mmgdino_b              (plain class names)
#   propose.sbatch sam3 / mmgdino_l --names-file <mx> --tag mx  (Mistral-Large-4 expanded names)
#   verify.sbatch <verifier> --pred $FUSED --topk 30 --names-file <mx>   (after step 1)
# Usage: scripts/sota/zs_top.sh SPLIT GROUP STEP   (STEP = fuse | score; VERIFIER env, default q122)
set -euo pipefail
cd "$(dirname "$0")"
source ../../research/rf100vl_sota/env.sh
SPLIT=${1:-test}; GROUP=${2:-all}; STEP=${3:-fuse}
C=../../cache/sota; F=$C/fused; V=${VERIFIER:-q122}
ALPHA=0.25; P_REST=0.05; IOU=0.7
case $STEP in
  fuse)  # sam3_mx and mmgdino_l_mx are first merged with themselves (several phrases per class)
    for m in sam3_mx mmgdino_l_mx; do
      uv run python fuse.py --src $P/$m:1 --out $F/${m}_self --iou $IOU --split $SPLIT --group $GROUP
    done
    uv run python fuse.py --src $P/sam3:1 --src $P/mmgdino_l:1 --src $P/mmgdino_b:1 \
      --src $F/sam3_mx_self:1 --src $F/mmgdino_l_mx_self:1 --out $F/five --iou $IOU \
      --split $SPLIT --group $GROUP
    uv run python evaluate.py --pred $F/five --split $SPLIT --group $GROUP --name zs_five ;;
  score)
    uv run python rescore.py --pred $F/five --verify $C/verify/${V}_five_desc --out $F/five_${V} \
      --split $SPLIT --group $GROUP --alpha $ALPHA --p-rest $P_REST
    uv run python evaluate.py --pred $F/five_${V} --split $SPLIT --group $GROUP --name zs_top_${V} ;;
esac
