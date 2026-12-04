# ovannot: automatic image annotation on out-of-distribution data

`ovannot` compares pipelines that annotate images automatically with open-vocabulary models, on
datasets unlike internet pre-training data (medical, industrial, aerial, documents...). The task
is **detection**: given the class names (and, in the 10-shot setting, 10 labelled images per
class), find every instance: a box, a label and a score. Benchmark: **RF100-VL** (100 public
datasets, official test protocol).

An earlier classification track (ELEVATER open-set subset, 2026-10) was removed on 2026-12-04;
its code and results are in the git tag `pre-task1-removal-2026-12-04`.

## Results

**Start with [`results/REPORT_FULL.ipynb`](results/REPORT_FULL.ipynb)** (the full report, with
images) and [`results/leaderboard.md`](results/leaderboard.md) (every number, ranked, one table per
evaluation set and setting).

Settings are never mixed: `zero_shot` = image + verbatim class names (the setting of the published
zero-shot numbers); `zero_shot_llm_names` = an LLM first rewrites the class names (a separate
setting since 2026-12-02); `few_shot` = + the 10 labelled images per class; `few_shot_llm_names` =
10-shot fused with a pipeline that uses rewritten names.

| RF100-VL full test, mean mAP over 100 datasets | Setting | Ours | Best published |
|---|---|---:|---:|
| Best ([`p10_fusion:zs_best`](configs/pipelines/p10_fusion/): SAM 3 + MM-GDINO-L + 3 MLLMs' boxes tightened by SAM 3; images sent to the Mistral API) | `zero_shot` | **26.94** | 15.7¹ |
| Detectors only, fused ([`p10_fusion:zs_det3`](configs/pipelines/p10_fusion/): SAM 3 + MM-GDINO-L + MM-GDINO-B) | `zero_shot` | 19.18 | |
| Efficient, about 0.25 GPU-s per image ([`p10_fusion:zs_eff`](configs/pipelines/p10_fusion/): SAM 3 + YOLOE + Qwen3.5-9B boxes) | `zero_shot` | 18.97 | |
| Best ([`p10_fusion:top_tight`](configs/pipelines/p10_fusion/)) | `zero_shot_llm_names` | **28.21** | |
| Open models only, no API ([`p10_fusion:top_q122`](configs/pipelines/p10_fusion/)) | `zero_shot_llm_names` | 25.08 | |
| Efficient, about 0.27 GPU-s per image ([`p10_fusion:zsl_eff`](configs/pipelines/p10_fusion/)) | `zero_shot_llm_names` | 20.68 | |
| Fine-tuned MM-GDINO-B + -L fused ([`p10_fusion:fs_bl`](configs/pipelines/p10_fusion/)) | `few_shot` | 39.38 | 41.9 |
| `fs_bl` + the zero-shot `five` ([`p10_fusion:fs_top`](configs/pipelines/p10_fusion/)) | `few_shot_llm_names` | **40.97** | |

¹ Published as MM-Grounding-DINO-L, GroundingDINO or gDino-T depending on the source (identity not
settled); our MM-GDINO-L run scores 15.86.

Three pipelines: [`p10_fusion`](configs/pipelines/p10_fusion/) (box sources → weighted box fusion →
optional MLLM judge; every result above is one of its variants),
[`p20_finetune`](configs/pipelines/p20_finetune/) (MM-GDINO fine-tuned per dataset, a source of
`p10_fusion`) and [`p30_agent`](configs/pipelines/p30_agent/) (an MLLM calling SAM 3, zoom and drawing
tools).

## Repository map

| Path | What it holds |
|---|---|
| [`results/`](results/) | `REPORT_FULL.ipynb`, `leaderboard.md`, detailed notebooks with images (`notebooks/`), every results JSON (`metrics/`), analyses, API usage |
| [`src/ovannot/`](src/ovannot/) | The library: `rf100vl/` (detection pipelines: detectors, MLLMs, fusion, verifier, tightening, fine-tuning, agents, evaluation, analysis), `core/` (types, COCO I/O), `eval/` (frozen evaluation), `utils/` |
| [`configs/`](configs/) | [`pipelines/`](configs/pipelines/): one folder per pipeline, README (what, diagram, results, how to reproduce) + `sources.yaml` / `variants.yaml` (fusion) or `recipe.yaml` (fine-tuning, agent, builder); models (revision, licence); `datasets/` (RF100-VL source, licence, download, dev subset); `rf100vl/` (evaluation lists, LLM-expanded names, prompts) |
| [`scripts/`](scripts/) | Leaderboard and report builders, `slurm/` GPU jobs, `serving/` model servers |
| [`papers/`](papers/) | The papers the project builds on: PDFs (git-ignored) and a short summary of each, with its RF100-VL claims |
| [`tests/`](tests/) | Unit tests, evaluation sanity tests, recipe consistency tests |

Git-ignored: `data/` (datasets), `cache/` (model outputs, e.g. `cache/rf100vl/` predictions),
`logs/`.

## Quickstart

Requires [uv](https://docs.astral.sh/uv/) and Linux. On the cluster, CPU work runs on the x86
login node, GPU work in SLURM jobs on the aarch64 nodes (see `scripts/slurm/`).

```bash
uv sync                                          # dependencies (CPU base)
uv run pytest                                    # tests without GPU or network
source scripts/env.sh                            # login node: x86 tooling venv
python -m ovannot.rf100vl.recipe p10_fusion:top_tight   # a fusion variant from the cached model outputs (CPU)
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
