#!/bin/bash
# Cache proposals of one detector on RF100-VL, one shard of datasets per GPU.
# Usage: sbatch --gres=gpu:N --time=HH:MM:SS scripts/sota/propose.sbatch MODEL DATASETS [extra args]
#   DATASETS: comma list or @file; extra args go to scripts/sota/propose.py.
#SBATCH -p defq -c 36 -J sota-propose -o logs/sota/%x_%j.log
set -euo pipefail
module use /lustre/work/pdl16831/shared/modulefiles && module load ohmyjob
cd "${SLURM_SUBMIT_DIR:-.}"
MODEL=$1; DATASETS=$2; shift 2
PY=${SOTA_PY:-python3}
SIF=/lustre/work/pdl16831/shared/vllm-sifs/vllm_cuda13.sif
OUT=${SOTA_OUT:-/lustre/work/pdl16831/udlf0da1f/Image_annotation/cache/sota/proposals}
N=$(nvidia-smi -L | wc -l)
# SOTA_SHARD=i/n: run that one shard (1-GPU jobs schedule faster on a busy cluster)
for i in $(seq 0 $((N - 1))); do
  SH=${SOTA_SHARD:-$i/$N}
  CUDA_VISIBLE_DEVICES=$i srun --overlap -n1 ohmyjob apptainer exec --nv --bind /lustre \
    --env HF_HUB_OFFLINE=1,TRANSFORMERS_VERBOSITY=error "$SIF" \
    "$PY" scripts/sota/propose.py --model "$MODEL" --datasets "$DATASETS" --shard "$SH" \
    --out "$OUT" "$@" &
done
wait
