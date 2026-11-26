#!/bin/bash
# Serve an MLLM with vLLM on this job's GPU(s) and run MLLM-alone detection (mllm_detect.py).
# Usage: sbatch --gres=gpu:N --time=HH:MM:SS scripts/sota/mllm_detect.sbatch MODEL_CFG TAG [mllm_detect.py args]
# mllm_detect.py writes only complete datasets and exits non-zero when calls failed (3 at once
# when the server stopped answering), so the server is restarted and the run resumed, up to
# ${ATTEMPTS:-4} times. The job fails (loudly) if datasets are still missing after that.
#SBATCH -p defq -c 36 --gres=gpu:1 -J sota-mllmdet -o logs/sota/%x_%j.log
set -euo pipefail
module use /lustre/work/pdl16831/shared/modulefiles && module load ohmyjob
cd "${SLURM_SUBMIT_DIR:-.}"
export HF_HUB_CACHE=/lustre/work/pdl16831/udlf0da1f/.cache/huggingface OVANNOT_LOGS=$PWD/logs/sota/$SLURM_JOB_ID
NAME=$1; TAG=$2; shift 2
PORT=$((20000 + SLURM_JOB_ID % 20000))  # one port per job: vLLM binds with SO_REUSEPORT
SERVED=$(grep -E '^served_model_name:' configs/models/$NAME.yaml | sed -E 's/^served_model_name: *//')
stop_vllm() {  # every vLLM process of THIS job (API server, engine core, workers), not others'
  local pids
  pids=$(scontrol listpids "$SLURM_JOB_ID" 2>/dev/null | awk 'NR > 1 {print $1}' |
    while read -r p; do grep -qa -E "vllm|VLLM" "/proc/$p/cmdline" 2>/dev/null && echo "$p"; done || true)
  [[ -z "$pids" ]] && return 0
  kill $pids 2>/dev/null || true; sleep 15; kill -9 $pids 2>/dev/null || true
  for _ in $(seq 1 30); do  # wait until this job's GPUs are free again
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -1 || echo 0)
    (( used < 2000 )) && return 0
    sleep 10
  done
}
source scripts/sota/vllm_watchdog.sh
start_watchdog "$OVANNOT_LOGS/vllm_$NAME.log"
for attempt in $(seq 1 "${ATTEMPTS:-4}"); do
  stop_vllm
  [[ $attempt -gt 1 ]] && cp "$OVANNOT_LOGS/vllm_$NAME.log" "$OVANNOT_LOGS/vllm_$NAME.attempt$((attempt - 1)).log" || true
  echo "attempt $attempt $(date +%T): starting vLLM"
  serving/launch_vllm.sh "$NAME" $PORT --max-num-seqs 128 ${VLLM_EXTRA:-}
  echo "attempt $attempt $(date +%T): vLLM ready"
  if srun --overlap ohmyjob apptainer exec --bind /lustre --env NO_PROXY=127.0.0.1,localhost \
      /lustre/work/pdl16831/shared/vllm-sifs/vllm_cuda13.sif \
      python3 scripts/sota/mllm_detect.py --backend vllm --model "$SERVED" --tag "$TAG" \
      --endpoint http://127.0.0.1:$PORT/v1 "$@"; then
    echo "done $(date +%T)"; kill $WATCHDOG_PID 2>/dev/null || true; exit 0
  fi
  echo "MLLM-DETECT ATTEMPT $attempt FAILED $(date +%T); restarting the server" >&2
done
echo "MLLM-DETECT FAILED after ${ATTEMPTS:-4} attempts: datasets missing, see FAILED lines" >&2
exit 1
