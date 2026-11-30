#!/bin/bash
# Serve an MLLM with vLLM on this job's GPU and verify cached proposals with it.
# Usage: sbatch --time=HH:MM:SS scripts/slurm/verify.sbatch MODEL_CFG [verify.py args]
#SBATCH -p defq -c 36 --gres=gpu:1 -J rfvl-verify -o logs/rf100vl/%x_%j.log
set -euo pipefail
module use /lustre/work/pdl16831/shared/modulefiles && module load ohmyjob
cd "${SLURM_SUBMIT_DIR:-.}"
export HF_HUB_CACHE=${HF_HUB_CACHE:-$PWD/../.cache/huggingface} OVANNOT_LOGS=$PWD/logs/rf100vl/$SLURM_JOB_ID
NAME=$1; shift
# One port per job: vLLM binds with SO_REUSEPORT, so two jobs on one node sharing a port would
# silently split requests between their servers (possibly different models).
PORT=$((20000 + SLURM_JOB_ID % 20000))
SERVED=$(grep -E '^served_model_name:' configs/models/$NAME.yaml | sed -E 's/^served_model_name: *//')
# The 122B engine (tensor parallel 2) died mid-run on 2026-11-01 ("RPC call to sample_tokens
# timed out"). verify.py now exits non-zero when calls fail and writes only complete datasets,
# so restart the server and resume, up to 4 times.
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
# Prefix caching is OFF since 2026-11-19: with it, Qwen3.5 (hybrid attention) engines hung or
# died in every long test job (2026-11-02); dev MLLM jobs without it ran clean. PREFIX_CACHE=1
# restores it. A watchdog kills a stalled engine so that the loop below restarts it.
source scripts/slurm/vllm_watchdog.sh
start_watchdog "$OVANNOT_LOGS/vllm_$NAME.log"
PC=""; [[ "${PREFIX_CACHE:-0}" == 1 ]] && PC="--enable-prefix-caching"
for attempt in $(seq 1 "${ATTEMPTS:-4}"); do
  stop_vllm
  [[ $attempt -gt 1 ]] && cp "$OVANNOT_LOGS/vllm_$NAME.log" "$OVANNOT_LOGS/vllm_$NAME.attempt$((attempt - 1)).log" || true
  echo "attempt $attempt $(date +%T): starting vLLM"
  scripts/serving/launch_vllm.sh "$NAME" $PORT --max-num-seqs 256 $PC ${VLLM_EXTRA:-}
  echo "attempt $attempt $(date +%T): vLLM ready"
  if srun --overlap ohmyjob apptainer exec --env PYTHONPATH=$PWD/src --bind /lustre --env NO_PROXY=127.0.0.1,localhost \
      /lustre/work/pdl16831/shared/vllm-sifs/vllm_cuda13.sif \
      python3 -m ovannot.rf100vl.verify --model "$SERVED" --endpoint http://127.0.0.1:$PORT/v1 "$@"; then
    echo "done $(date +%T)"; kill $WATCHDOG_PID 2>/dev/null || true; exit 0
  fi
  echo "VERIFY ATTEMPT $attempt FAILED $(date +%T); restarting the server" >&2
done
echo "VERIFY FAILED after ${ATTEMPTS:-4} attempts" >&2
exit 1
