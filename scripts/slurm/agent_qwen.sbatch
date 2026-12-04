#!/bin/bash
# Detection agent driven by an open MLLM served with vLLM tool calling (ovannot.rf100vl.agent.run
# --agent openai). The SAM 3 tool server is the separate agent_sam3_server.sbatch job (its address
# is read from cache/rf100vl/agent/server_C.txt). Runs are lines of QUEUE_FILE, executed in order:
#   TAG|IMAGES_JSON|SPLIT|extra run.py args
# Each run resumes per image; if images are missing after a run (engine death), vLLM is restarted
# and the run repeated, up to ATTEMPTS times.
# Usage: sbatch --gres=gpu:2 --time=HH:MM:SS scripts/slurm/agent_qwen.sbatch MODEL_CFG QUEUE_FILE
#SBATCH -p defq -c 36 --gres=gpu:2 -J rfvl_agent_qwen -o logs/rf100vl/%x_%j.log
set -euo pipefail
module use /lustre/work/pdl16831/shared/modulefiles && module load ohmyjob
cd "${SLURM_SUBMIT_DIR:-.}"
export HF_HUB_CACHE=${HF_HUB_CACHE:-$PWD/../.cache/huggingface} OVANNOT_LOGS=$PWD/logs/rf100vl/$SLURM_JOB_ID
NAME=$1; QUEUE=$2
SIF=/lustre/work/pdl16831/shared/vllm-sifs/vllm_cuda13.sif
PORT=$((20000 + SLURM_JOB_ID % 20000))  # one port per job: vLLM binds with SO_REUSEPORT
SERVED=$(grep -E '^served_model_name:' configs/models/$NAME.yaml | sed -E 's/^served_model_name: *//')
SERVER_FILE=${SERVER_FILE:-cache/rf100vl/agent/server_C.txt}  # written by agent_sam3_server.sbatch
for _ in $(seq 1 180); do [[ -s $SERVER_FILE ]] && break; sleep 10; done  # SAM 3 job up
SERVER=$(cut -d' ' -f1 "$SERVER_FILE")
stop_vllm() {  # every vLLM process of THIS job
  local pids
  pids=$(scontrol listpids "$SLURM_JOB_ID" 2>/dev/null | awk 'NR > 1 {print $1}' |
    while read -r p; do grep -qa -E "vllm|VLLM" "/proc/$p/cmdline" 2>/dev/null && echo "$p"; done || true)
  [[ -z "$pids" ]] && return 0
  kill $pids 2>/dev/null || true; sleep 15; kill -9 $pids 2>/dev/null || true; sleep 20
}
start_vllm() {
  scripts/serving/launch_vllm.sh "$NAME" $PORT --tensor-parallel-size 2 --max-model-len 65536 \
    --limit-mm-per-prompt '{"image": 16}' --max-num-seqs 16 --enable-auto-tool-choice \
    --tool-call-parser qwen3_coder --reasoning-parser qwen3 ${VLLM_EXTRA:-}
}
missing() {  # images of the list not yet in records.jsonl
  python3 - "$1" "$2" <<'PY'
import json, sys, pathlib
want = {f"{d}/{i}" for d, ids in json.load(open(sys.argv[2])).items() for i in ids}
rec = pathlib.Path(sys.argv[1]) / "records.jsonl"
done = {json.loads(x)["image_id_full"] for x in rec.read_text().splitlines() if x.strip()} if rec.exists() else set()
print(len(want - done))
PY
}
start_vllm
while IFS='|' read -r TAG IMAGES SPLIT EXTRA; do
  [[ -z "$TAG" || "$TAG" == \#* ]] && continue
  for attempt in $(seq 1 "${ATTEMPTS:-3}"); do
    echo "=== $(date +%T) $TAG attempt $attempt"
    srun --overlap ohmyjob apptainer exec --env PYTHONPATH=$PWD/src --bind /lustre \
      --env OVANNOT_DATA=$PWD/data "$SIF" \
      python3 -m ovannot.rf100vl.agent.run --agent openai --endpoint http://127.0.0.1:$PORT/v1 \
      --server "$SERVER" --model "$SERVED" --tag "$TAG" --images "$IMAGES" --split "$SPLIT" \
      $EXTRA < /dev/null || echo "run $TAG exited non-zero"
    n=$(missing cache/rf100vl/agent_c/$TAG "$IMAGES")
    echo "=== $(date +%T) $TAG: $n images missing"
    [[ "$n" == 0 ]] && break
    stop_vllm; start_vllm
  done
done < "$QUEUE"
stop_vllm
echo "queue done $(date +%T)"
