# Serving

Models run on the B200 cluster (aarch64 compute nodes). MLLMs are served with vLLM behind
OpenAI-compatible endpoints; the pipelines reach them through `configs/models/*.yaml` and never
know where they run. One `launch_<model>.sh` per model, with a health check.

**State (2026-10-28, D13).** Servers run inside the cluster's vLLM Apptainer image
(`/lustre/work/pdl16831/shared/vllm-sifs/vllm_cuda13.sif`: vLLM 0.23.1, transformers 5.13,
torch 2.11 cu130, aarch64), one GPU each, on the node of the job that uses them:

| Script | Serves | Endpoint (config) |
|---|---|---|
| `launch_vllm.sh <model> [port]` | any `openai_mllm` model of `configs/models/` | `http://127.0.0.1:8000/v1` |
| `launch_sam3.sh [port]` | SAM 3 through `sam3_server.py` (`/health`, `/detect`) | `http://127.0.0.1:8100` |

Both wait for the health check and fail loudly. Weights are read offline from `$HF_HUB_CACHE`
(prefetch them on the login node). `scripts/slurm/run_experiment.sbatch` starts the servers
listed in `SERVE`, exports their endpoints (`endpoint_env` of each model config), then runs the
smoke tests and / or the experiment:

```bash
SERVE="vllm:qwen3_vl_30b siglip:siglip2_so400m" sbatch scripts/slurm/run_experiment.sbatch --smoke \
    --exp configs/experiments/c01_rar_siglip2_qwen3vl_elevater_dev_described.yaml
```

Model traffic never goes through the cluster proxy (`trust_env=False`).

The RF100-VL GPU jobs (`scripts/slurm/{mllm,verify}.sbatch`) start their vLLM server with
`launch_vllm.sh` themselves; the detectors, SAM 3 tightening and fine-tuning run in-process in
the container (`scripts/slurm/{propose,tighten,finetune}.sbatch`).

Models with a config (revision and licence recorded in `configs/models/<name>.yaml`):

| Model | Hugging Face id | Licence (recorded) | Used by |
|---|---|---|---|
| SAM 3 | `facebook/sam3` | SAM License; TODO(verify) full text | detectors, tightening, agent tool (p10–p17) |
| Qwen3.5-122B-A10B | `Qwen/Qwen3.5-122B-A10B` | apache-2.0 | MLLM boxes, crop verifier (p14, p15, p16) |
| Qwen3.5-9B | `Qwen/Qwen3.5-9B` | apache-2.0 | MLLM boxes (p12) |
| Qwen3.6-35B-A3B | `Qwen/Qwen3.6-35B-A3B` | apache-2.0 | 10-shot verifier (partial), open agent (dropped) |
| Qwen3-VL-30B-A3B-Instruct | `Qwen/Qwen3-VL-30B-A3B-Instruct` | apache-2.0 | task 1 (c01), mini-test MLLM |
| SigLIP 2 So400m/14 @ 384 | `google/siglip2-so400m-patch14-384` | apache-2.0 | task 1 (c00, c01) |

MM-Grounding-DINO-L / -B (`ovannot.rf100vl.propose.MMGDINO`) have no config yet: their licence is
not recorded (`question.txt` Q4).
