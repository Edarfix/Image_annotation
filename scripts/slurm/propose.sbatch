#!/bin/bash
# Cache proposals of one detector on RF100-VL, one shard of datasets per GPU.
# Usage: sbatch --gres=gpu:N --time=HH:MM:SS scripts/slurm/propose.sbatch MODEL DATASETS [extra args]
#   DATASETS: comma list or @file; extra args go to ovannot.rf100vl.propose.
#SBATCH -p defq -c 36 -J rfvl-propose -o logs/rf100vl/%x_%j.log
set -euo pipefail
module use /lustre/work/pdl16831/shared/modulefiles && module load ohmyjob
cd "${SLURM_SUBMIT_DIR:-.}"
MODEL=$1; DATASETS=$2; shift 2
PY=${SOTA_PY:-python3}
SIF=/lustre/work/pdl16831/shared/vllm-sifs/vllm_cuda13.sif
OUT=${SOTA_OUT:-$PWD/cache/rf100vl/proposals}
N=$(nvidia-smi -L | wc -l)
# SOTA_SHARD=i/n: run that one shard (1-GPU jobs schedule faster on a busy cluster)
for i in $(seq 0 $((N - 1))); do
  SH=${SOTA_SHARD:-$i/$N}
  CUDA_VISIBLE_DEVICES=$i srun --overlap -n1 ohmyjob apptainer exec --env PYTHONPATH=$PWD/src --nv --bind /lustre \
    --env HF_HUB_OFFLINE=1,TRANSFORMERS_VERBOSITY=error "$SIF" \
    "$PY" -m ovannot.rf100vl.propose --model "$MODEL" --datasets "$DATASETS" --shard "$SH" \
    --out "$OUT" "$@" &
done
wait
