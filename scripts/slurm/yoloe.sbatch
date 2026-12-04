#!/bin/bash
# YOLOE proposals (text prompts = verbatim class names) on RF100-VL, one shard of datasets per GPU.
# Usage: sbatch -J rfvl_a1_yoloe --gres=gpu:N --time=HH:MM:SS scripts/slurm/yoloe.sbatch MODEL DATASETS [extra args]
#   MODEL: yoloe_26x | yoloe_26l | yoloe_11l | yoloe_v8l; extra args go to ovannot.rf100vl.propose
#   (e.g. --splits valid --imgsz 1280 --tag i1280). Several runs one after the other (MODEL = -):
#   RUNS="yoloe_26x|--splits valid;yoloe_26l|--splits valid" sbatch ... scripts/slurm/yoloe.sbatch - DATASETS
# YOLOE_DEVICE=cpu: run on CPU (a CPU-only job, e.g. -c 36 without --gres).
# SOTA_SHARD=i/n: run that one shard on the job's GPU (1-GPU jobs schedule faster).
# Venv: scripts/setup/yoloe_env.sh (container python + Ultralytics); weights in $WORKING_DIR/.cache/ultralytics.
#SBATCH -p defq -c 36 -o logs/rf100vl/%x_%j.log
set -euo pipefail
module use /lustre/work/pdl16831/shared/modulefiles && module load ohmyjob
cd "${SLURM_SUBMIT_DIR:-.}"
MODEL=$1; DATASETS=$2; shift 2
PY=/lustre/work/pdl16831/udlf0da1f/.envs/Image_annotation__arm-container-yoloe/bin/python
SIF=/lustre/work/pdl16831/shared/vllm-sifs/vllm_cuda13.sif
OUT=${SOTA_OUT:-$PWD/cache/rf100vl/proposals}
DEVICE=${YOLOE_DEVICE:-cuda}  # YOLOE_DEVICE=cpu: a CPU-only job (no --gres), one shard (SOTA_SHARD)
if [ "$DEVICE" = cpu ]; then N=1; NV=""; else N=$(nvidia-smi -L | wc -l); NV="--nv"; fi
RUNS=${RUNS:-"$MODEL|$*"}
IFS=';' read -ra LIST <<< "$RUNS"
for run in "${LIST[@]}"; do
  M=${run%%|*}; ARGS=${run#*|}
  for i in $(seq 0 $((N - 1))); do
    # shellcheck disable=SC2086
    CUDA_VISIBLE_DEVICES=$i srun --overlap -n1 ohmyjob apptainer exec --env PYTHONPATH=$PWD/src $NV \
      --bind /lustre --env HF_HUB_OFFLINE=1 "$SIF" \
      "$PY" -m ovannot.rf100vl.propose --model "$M" --datasets "$DATASETS" --shard "${SOTA_SHARD:-$i/$N}" \
      --out "$OUT" --device "$DEVICE" $ARGS &
  done
  wait
done
