#!/bin/bash
# Source from a SLURM job script that defines stop_vllm. Starts a background loop that kills this
# job's vLLM server when its engine has stalled: STALL_LINES (default 18, = 3 min) consecutive
# "Engine 000" stat lines with zero prompt and zero generation throughput while requests are
# running. Seen on 2026-11-02 with Qwen3.5-9B + --enable-prefix-caching (hung 3 h, /health OK).
# The killed server makes the client fail, exit non-zero, and the job's loop restart + resume.
# Usage: start_watchdog LOGFILE
start_watchdog() {
  local log=$1 n=${STALL_LINES:-18}
  (
    while sleep 60; do
      [[ -f "$log" ]] || continue
      stalled=$(grep "Engine 000:" "$log" | tail -n "$n" |
        grep -c "Avg prompt throughput: 0.0 tokens/s, Avg generation throughput: 0.0 tokens/s, Running: [1-9]" || true)
      if (( stalled >= n )); then
        echo "VLLM WATCHDOG $(date +%T): engine stalled for $n stat lines, killing vLLM" >&2
        cp "$log" "${log%.log}.stall_$(date +%H%M%S).log"; : > "$log"
        stop_vllm
      fi
    done
  ) &
  WATCHDOG_PID=$!
}
