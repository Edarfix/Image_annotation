#!/usr/bin/env bash
# Evaluations whose GPU parts finished on 2026-11-01 but were never scored (CPU only).
set -euo pipefail
cd "$(dirname "$0")/.."
source ../../research/rf100vl_sota/env.sh
C=../../cache/sota; F=$C/fused
echo "== zero-shot top: five + Qwen3.5-122B verifier (test)"
VERIFIER=q122 ./zs_top.sh test all score
echo "== few-shot: fine-tuned MM-GDINO-L alone (test)"
uv run python evaluate.py --pred $P/ft_mmgdino_l_v2 --split test --group all --name fs_ft_l_v2
echo "== few-shot: WBF ft-B + ft-L (IoU 0.7), then + zero-shot five (2:2:1) (test)"
uv run python fuse.py --src $P/ft_mmgdino_b_v2:1 --src $P/ft_mmgdino_l_v2:1 --out $F/fs_bl_0.7 --iou 0.7 --split test --group all
uv run python evaluate.py --pred $F/fs_bl_0.7 --split test --group all --name fs_bl_0.7
uv run python fuse.py --src $P/ft_mmgdino_b_v2:2 --src $P/ft_mmgdino_l_v2:2 --src $F/five:1 --out $F/fs_bl_five --iou 0.7 --split test --group all
uv run python evaluate.py --pred $F/fs_bl_five --split test --group all --name fs_bl_five
echo "== few-shot efficient: WBF ft-B : eff3 = 4:1 (test)"
uv run python fuse.py --src $P/ft_mmgdino_b_v2:4 --src $F/eff3:1 --out $F/fs_b_eff3_4 --iou 0.7 --split test --group all
uv run python evaluate.py --pred $F/fs_b_eff3_4 --split test --group all --name fs_b_eff3_4
echo done
