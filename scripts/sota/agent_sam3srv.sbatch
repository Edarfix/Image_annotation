#!/bin/bash
# SAM 3 server for the sandboxed zero-shot agent (workstream C): sam3_prompt_server.py on one GPU,
# address "ip:port jobid" in cache/sota/agent/server_C.txt once the model is loaded. Keep it up only
# while agents run: give it a --time that matches the run.
# Usage: sbatch --time=HH:MM:SS scripts/sota/agent_sam3srv.sbatch
#SBATCH -p defq -c 16 --gres=gpu:1 --time=02:00:00 -J rfvl_C_sam3srv -o logs/sota/%x_%j.log
set -euo pipefail
module use /lustre/work/pdl16831/shared/modulefiles && module load ohmyjob
cd "${SLURM_SUBMIT_DIR:-.}"
PORT=$((20000 + SLURM_JOB_ID % 20000))  # one port per job (see verify.sbatch)
SIF=/lustre/work/pdl16831/shared/vllm-sifs/vllm_cuda13.sif
srun ohmyjob apptainer exec --nv --bind /lustre \
  --env HF_HUB_OFFLINE=1,TRANSFORMERS_VERBOSITY=error,OVANNOT_DATA=/lustre/work/pdl16831/udlf0da1f/Image_annotation/data \
  "$SIF" python3 scripts/sota/sam3_prompt_server.py --port "$PORT" \
  --address-file cache/sota/agent/server_C.txt
