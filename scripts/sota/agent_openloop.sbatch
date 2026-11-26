#!/bin/bash
# Agent service job (workstream C): SAM 3 server + a vLLM tool-calling MLLM on ONE GPU.
# - The SAM 3 address is also written to cache/sota/agent/server_C.txt, so the login-node harness
#   (agent_run.py: Claude, codex) can use this job's SAM 3 too.
# - Open-model runs (agent_openloop.py, inside the job) are read from a queue file, one per line,
#   "TAG|IMAGES_JSON|SPLIT|extra agent_openloop.py args"; a line "END" stops the job.
# Usage: sbatch --time=HH:MM:SS scripts/sota/agent_openloop.sbatch MODEL_CFG [QUEUE_FILE]
#SBATCH -p defq -c 36 --gres=gpu:1 -J rfvl_C_agentsrv -o logs/sota/%x_%j.log
set -euo pipefail
module use /lustre/work/pdl16831/shared/modulefiles && module load ohmyjob
cd "${SLURM_SUBMIT_DIR:-.}"
export HF_HUB_CACHE=/lustre/work/pdl16831/udlf0da1f/.cache/huggingface OVANNOT_LOGS=$PWD/logs/sota/$SLURM_JOB_ID
NAME=$1; QUEUE=${2:-cache/sota/agent/openjob_queue.txt}; touch $QUEUE
SIF=/lustre/work/pdl16831/shared/vllm-sifs/vllm_cuda13.sif
P1=$((20000 + SLURM_JOB_ID % 20000)); P2=$((P1 + 1))  # one port pair per job (SO_REUSEPORT)
ADDR=cache/sota/agent/server_C_$SLURM_JOB_ID.txt; rm -f $ADDR
srun --overlap ohmyjob apptainer exec --nv --bind /lustre \
  --env HF_HUB_OFFLINE=1,TRANSFORMERS_VERBOSITY=error,OVANNOT_DATA=$PWD/data \
  "$SIF" python3 scripts/sota/sam3_prompt_server.py --port $P1 --address-file $ADDR &
for _ in $(seq 1 120); do [[ -s $ADDR ]] && break; sleep 5; done
[[ -s $ADDR ]] || { echo "SAM 3 server did not start"; exit 1; }
sleep 20  # uvicorn bind after the address file is written
cp $ADDR cache/sota/agent/server_C.txt
SERVED=$(grep -E '^served_model_name:' configs/models/$NAME.yaml | sed -E 's/^served_model_name: *//')
serving/launch_vllm.sh "$NAME" $P2 --max-model-len 65536 --limit-mm-per-prompt '{"image": 16}' \
  --gpu-memory-utilization 0.55 --max-num-seqs 64 --enable-auto-tool-choice \
  --tool-call-parser qwen3_coder --reasoning-parser qwen3 ${VLLM_EXTRA:-}
echo "ready: sam3 :$P1 vllm :$P2; queue $QUEUE"
N=0
while true; do
  mapfile -t LINES < "$QUEUE"
  if (( ${#LINES[@]} > N )); then
    RUN=${LINES[$N]}; N=$((N + 1))
    [[ "$RUN" == END ]] && break
    [[ -z "$RUN" || "$RUN" == \#* ]] && continue
    IFS='|' read -r TAG IMAGES SPLIT EXTRA <<< "$RUN"
    echo "=== $(date +%T) run $TAG $IMAGES $SPLIT $EXTRA"
    srun --overlap ohmyjob apptainer exec --bind /lustre --env OVANNOT_DATA=$PWD/data "$SIF" \
      python3 scripts/sota/agent_openloop.py --endpoint http://127.0.0.1:$P2/v1 \
      --server 127.0.0.1:$P1 --model "$SERVED" --tag "$TAG" --images "$IMAGES" --split "$SPLIT" \
      $EXTRA > logs/sota/agent_open_$TAG.log 2>&1 || echo "run $TAG failed"
    echo "=== $(date +%T) done $TAG"
  else
    sleep 30
  fi
done
