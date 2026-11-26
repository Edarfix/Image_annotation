#!/bin/bash
# SAM 3 box tightening (scripts/sota/tighten.py) of several cached prediction sets, one shard of
# datasets per GPU. Output: cache/sota/tight/<TAG>/<dataset>/<SPLIT>.jsonl.
# Usage: sbatch --gres=gpu:N --time=HH:MM:SS -J rfvl_A_tight scripts/sota/tighten.sbatch \
#          SPLIT DATASETS TOPK SRC_DIR:TAG [SRC_DIR:TAG ...]     (DATASETS: comma list or @file)
#SBATCH -p defq -c 36 -J rfvl_A_tight -o logs/sota/%x_%j.log
set -euo pipefail
module use /lustre/work/pdl16831/shared/modulefiles && module load ohmyjob
cd "${SLURM_SUBMIT_DIR:-.}"
SPLIT=$1; DATASETS=$2; TOPK=$3; shift 3
SIF=/lustre/work/pdl16831/shared/vllm-sifs/vllm_cuda13.sif
OUT=/lustre/work/pdl16831/udlf0da1f/Image_annotation/cache/sota/tight
N=$(nvidia-smi -L | wc -l)
for i in $(seq 0 $((N - 1))); do
  (
    for pair in "$@"; do
      CUDA_VISIBLE_DEVICES=$i srun --overlap -n1 ohmyjob apptainer exec --nv --bind /lustre \
        --env HF_HUB_OFFLINE=1,TRANSFORMERS_VERBOSITY=error "$SIF" \
        python3 scripts/sota/tighten.py --pred "${pair%%:*}" --out "$OUT/${pair##*:}" \
        --split "$SPLIT" --datasets "$DATASETS" --topk "$TOPK" --shard "$i/$N"
    done
  ) &
done
wait
