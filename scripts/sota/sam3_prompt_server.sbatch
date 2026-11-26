#!/bin/bash
# SAM 3 prompt-evaluation server for agent_sam3.py (agent + SAM 3 loop), one GPU.
# Usage: sbatch scripts/sota/sam3_prompt_server.sbatch
# Address ("ip:port jobid") is written to cache/sota/agent/server.txt once the model is loaded.
#SBATCH -p defq -c 36 --gres=gpu:1 --time=01:30:00 -J sota-agent -o logs/sota/%x_%j.log
set -euo pipefail
module use /lustre/work/pdl16831/shared/modulefiles && module load ohmyjob
cd "${SLURM_SUBMIT_DIR:-.}"
PORT=$((20000 + SLURM_JOB_ID % 20000))  # one port per job (see verify.sbatch)
SIF=/lustre/work/pdl16831/shared/vllm-sifs/vllm_cuda13.sif
srun ohmyjob apptainer exec --nv --bind /lustre \
  --env HF_HUB_OFFLINE=1,TRANSFORMERS_VERBOSITY=error,OVANNOT_DATA=/lustre/work/pdl16831/udlf0da1f/Image_annotation/data \
  "$SIF" python3 scripts/sota/sam3_prompt_server.py --port "$PORT"
