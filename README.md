# ovannot: automatic image annotation on out-of-distribution data

`ovannot` compares pipelines that annotate images automatically with open-vocabulary models, on
datasets unlike internet pre-training data (medical, industrial, aerial, documents...). Two tasks:

- **Task 2, detection** (the main track): given the class names (and, in the 10-shot setting, 10
  labelled images per class), find every instance: a box, a label and a score. Benchmark:
  **RF100-VL** (100 public datasets, official test protocol).
- **Task 1, classification**: give each image one of the classes of interest, or "none".
  Benchmark: an open-set split of ELEVATER (dev only so far).

## Results

**Start with [`results/REPORT_FULL.ipynb`](results/REPORT_FULL.ipynb)** (the full report, with
images) and [`results/leaderboard.md`](results/leaderboard.md) (every number, ranked).

| RF100-VL full test, mean mAP over 100 datasets | Ours | Best published |
|---|---:|---:|
| Zero-shot, top ([`p15_zs_top`](pipelines/p15_zs_top/)) | **27.68** | 15.7 |
| Zero-shot, open models only ([`p15_zs_top`](pipelines/p15_zs_top/), no API) | 25.08 | |
| Zero-shot, efficient: one detector, 0.15 GPU-s per image ([`p11_zs_sam3_mx`](pipelines/p11_zs_sam3_mx/)) | 18.70 | |
| 10-shot, top ([`p21_fs_top`](pipelines/p21_fs_top/)) | 40.97 | 41.9 |
| 10-shot, efficient ([`p22_fs_efficient`](pipelines/p22_fs_efficient/)) | 37.49 | |

## Repository map

| Path | What it holds |
|---|---|
| [`results/`](results/) | `REPORT_FULL.ipynb`, `leaderboard.md`, detailed notebooks with images (`notebooks/`), every results JSON (`metrics/`), analyses, API usage |
| [`pipelines/`](pipelines/) | One folder per pipeline: README (what, diagram, results, how to reproduce) + `recipe.yaml` (RF100-VL) or `pipeline.py` (task 1) |
| [`src/ovannot/`](src/ovannot/) | The library: `rf100vl/` (detection pipelines: detectors, MLLMs, fusion, verifier, tightening, fine-tuning, agents, evaluation, analysis), `core/`, `eval/` (frozen evaluation), `models/`, `runner/` (task 1) |
| [`configs/`](configs/) | Models (revision, licence), datasets, task-1 experiments, `rf100vl/` (evaluation lists, LLM-expanded names, prompts) |
| [`datasets/`](datasets/) | Dataset loaders and download scripts |
| [`scripts/`](scripts/) | Leaderboard and report builders, `slurm/` GPU jobs, `serving/` model servers |
| [`papers/`](papers/) | The papers the project builds on, and the RF100-VL literature with sources |
| [`tests/`](tests/) | Unit tests, evaluation sanity tests, pipeline contract tests |

Git-ignored: `data/` (datasets), `cache/` (model outputs, e.g. `cache/rf100vl/` predictions),
`logs/`.

## Quickstart

Requires [uv](https://docs.astral.sh/uv/) and Linux. On the cluster, CPU work runs on the x86
login node, GPU work in SLURM jobs on the aarch64 nodes (see `scripts/slurm/`).

```bash
uv sync                                          # dependencies (CPU base)
uv run pytest                                    # tests without GPU or network
source scripts/env.sh                            # login node: x86 tooling venv
python -m ovannot.rf100vl.recipe p15_zs_top      # CPU steps of a pipeline from the cached model outputs
python scripts/make_leaderboard.py               # results/leaderboard.md + pipeline READMEs
python scripts/build_report.py                   # results/REPORT_FULL.ipynb + results/notebooks/
```

## Data and confidentiality

Datasets, model weights, caches and predictions never enter git. Proprietary datasets are
processed by local models only; everything about them (loaders' outputs, runs, reports) lives in
folders whose name ends with `_private`, which git ignores.

## Evaluation sets and paid models

Tuning uses the dev sets only; reported numbers use the RF100-VL test split (full test, or the
seeded mini-tests mt10 ⊃ mt5 ⊃ mt2 of `configs/rf100vl/lists/`, 10 / 5 / 2 images per dataset).

**API and subscription models (GLM 5.3, Mistral Large 4, Claude, GPT) are evaluated by default on
mt2 or mt5 only, never more.** A run on mt10 or on the full test needs the owner's explicit OK
first (rule set by the owner on 2026-11-26). Mistral Large 4 v2 and GLM 5.3 flash v2 were run on
the full test before this rule; they are part of the zero-shot top pipeline. Local models (Qwen,
detectors) can run on the full test.
