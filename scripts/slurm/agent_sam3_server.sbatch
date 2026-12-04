#!/bin/bash
# SAM 3 server for the sandboxed zero-shot agent (workstream C): sam3_prompt_server.py on one GPU,
# address "ip:port jobid" in cache/rf100vl/agent/server_C.txt once the model is loaded. Keep it up only
# while agents run: give it a --time that matches the run.
# Usage: sbatch --time=HH:MM:SS scripts/slurm/agent_sam3_server.sbatch [ADDRESS_FILE]
# (default cache/rf100vl/agent/server_C.txt; agent v4 uses cache/rf100vl/agent/server_A3.txt, given
# to run.py with --server-file and to agent_qwen.sbatch with SERVER_FILE=...)
#SBATCH -p defq -c 16 --gres=gpu:1 --time=02:00:00 -J rfvl_C_sam3srv -o logs/rf100vl/%x_%j.log
set -euo pipefail
module use /lustre/work/pdl16831/shared/modulefiles && module load ohmyjob
cd "${SLURM_SUBMIT_DIR:-.}"
PORT=$((20000 + SLURM_JOB_ID % 20000))  # one port per job (see verify.sbatch)
SIF=/lustre/work/pdl16831/shared/vllm-sifs/vllm_cuda13.sif
ADDR=${1:-cache/rf100vl/agent/server_C.txt}
DEVICE=${DEVICE:-cuda}  # DEVICE=cpu: CPU-only job (sbatch --gres=gpu:0 -c 72), same bf16 model
NV=--nv; [[ $DEVICE == cpu ]] && NV=
srun ohmyjob apptainer exec --env PYTHONPATH=$PWD/src $NV --bind /lustre \
  --env HF_HUB_OFFLINE=1,TRANSFORMERS_VERBOSITY=error,OVANNOT_DATA=$PWD/data \
  "$SIF" python3 -m ovannot.rf100vl.agent.sam3_server --port "$PORT" \
  --address-file "$ADDR" --device "$DEVICE"
