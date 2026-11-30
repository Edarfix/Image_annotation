#!/bin/bash
# Few-shot fine-tune MM-GDINO per dataset, one shard of datasets per GPU.
# Usage: sbatch --gres=gpu:1 --time=HH:MM:SS scripts/slurm/finetune.sbatch MODEL DATASETS [extra args]
#   DATASETS: comma list or @file; extra args go to ovannot.rf100vl.finetune.
#   SOTA_SHARD=i/n picks one shard (1-GPU jobs); default: one shard per visible GPU.
#SBATCH -p defq -c 16 -J rfvl-ft -o logs/rf100vl/%x_%j.log
set -euo pipefail
module use /lustre/work/pdl16831/shared/modulefiles && module load ohmyjob
cd "${SLURM_SUBMIT_DIR:-.}"
MODEL=$1; DATASETS=$2; shift 2
PY=${SOTA_PY:-$PWD/../.envs/Image_annotation__arm-container-tf457/bin/python}
SIF=/lustre/work/pdl16831/shared/vllm-sifs/vllm_cuda13.sif
OUT=${SOTA_OUT:-$PWD/cache/rf100vl/proposals}
N=$(nvidia-smi -L | wc -l)
for i in $(seq 0 $((N - 1))); do
  SH=${SOTA_SHARD:-$i/$N}
  CUDA_VISIBLE_DEVICES=$i srun --overlap -n1 ohmyjob apptainer exec --env PYTHONPATH=$PWD/src --nv --bind /lustre \
    --env HF_HUB_OFFLINE=1,TRANSFORMERS_VERBOSITY=error,PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "$SIF" \
    "$PY" -m ovannot.rf100vl.finetune --model "$MODEL" --datasets "$DATASETS" --shard "$SH" \
    --out "$OUT" "$@" &
done
wait
