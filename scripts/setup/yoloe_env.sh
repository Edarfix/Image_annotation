#!/bin/bash
# Build the YOLOE venv (container python + Ultralytics) on an aarch64 node, inside the vLLM container.
# Usage (login node): srun -p defq --time=00:20:00 -c 8 -J rfvl_a1_env bash scripts/setup/yoloe_env.sh
# The venv sees the container's torch 2.11 / torchvision / cv2 (system site packages); Ultralytics is
# installed without dependencies (every package pinned, --no-deps) so that none of the container's
# packages (torch, torchvision, numpy, pillow, cv2) is replaced. Weights are not downloaded
# here (login node: $WORKING_DIR/.cache/ultralytics, configs/models/yoloe_*.yaml).
set -euo pipefail
module use /lustre/work/pdl16831/shared/modulefiles && module load ohmyjob
WD=/lustre/work/pdl16831/udlf0da1f
VENV=$WD/.envs/Image_annotation__arm-container-yoloe
SIF=/lustre/work/pdl16831/shared/vllm-sifs/vllm_cuda13.sif
apptainer exec --bind /lustre --env UV_CACHE_DIR=$WD/.cache/uv "$SIF" bash -c "
set -e
UV=$WD/.uv-arm/uv
[ -x $VENV/bin/python ] || \$UV venv --python /usr/bin/python3 --system-site-packages $VENV
export VIRTUAL_ENV=$VENV
\$UV pip install --no-deps ultralytics==8.4.211 \
  'clip @ https://github.com/ultralytics/CLIP/archive/7ffa84b3bfa40c42ecc1c77147a855e69cb2dd40.tar.gz'
\$UV pip install --no-deps ultralytics-thop==2.2.5 polars==2.2.0 polars-runtime-32==2.2.0 matplotlib==3.11.2 \\
  contourpy==1.4.0 cycler==0.12.1 fonttools==4.69.1 kiwisolver==1.5.1 pyparsing==3.3.3 \\
  python-dateutil==4.0.0 scipy==1.18.1 ftfy==6.3.1 wcwidth==0.9.5 nvidia-ml-py==13.615.71
$VENV/bin/python -c 'import ultralytics, clip, torch; from ultralytics import YOLOE; print(ultralytics.__version__, torch.__version__)'
"
