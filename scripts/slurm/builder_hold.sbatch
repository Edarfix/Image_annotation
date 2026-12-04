#!/bin/bash
# Holder job of one p40_builder session (src/ovannot/rf100vl/builder/run.py submits it when the
# session is about to start): it holds 1 GPU while Claude Code builds its pipeline; the agent's
# commands, the harness's pip installs and the final pipeline/predict.sh run as
# `srun --jobid --overlap` steps of this job (src/ovannot/rf100vl/builder/container.py).
# --time (set by run.py) = session GPU cap + prediction cap + 15 min = the dataset's hard GPU cap.
# Idle guard: the driver touches HEARTBEAT every minute; if it is older than IDLE_MIN minutes
# (driver dead), the job ends itself, so a holder never sits idle.
# Usage (by run.py): sbatch -J rfvl_a2_<sid> --time=MIN -c CPUS --gres=gpu:1 builder_hold.sbatch HEARTBEAT [IDLE_MIN]
#SBATCH -p defq -o logs/rf100vl/builder/%x_%j.log
set -uo pipefail
module use /lustre/work/pdl16831/shared/modulefiles && module load ohmyjob
HB=$1; IDLE=${2:-10}
echo "holder $SLURM_JOB_ID on $(hostname) $(date -Is), heartbeat $HB, idle limit $IDLE min"
srun --overlap -n1 -c1 ohmyjob sleep infinity &
while sleep 60; do
  if [ ! -e "$HB" ] || [ -n "$(find "$HB" -mmin +"$IDLE" 2>/dev/null)" ]; then
    echo "heartbeat stale or missing at $(date -Is): ending the holder"; scancel "$SLURM_JOB_ID"; exit 0
  fi
done
