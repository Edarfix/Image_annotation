# Working in this repository (agents and developers)

Cluster, tooling and workflow rules live in `../AGENTS.md`; read it too. Then read
[README.md](README.md), [results/REPORT_FULL.ipynb](results/REPORT_FULL.ipynb) (what was done and
why, with images) and [results/leaderboard.md](results/leaderboard.md). History before
2026-11-26 (briefs, decision log, lab notebooks, dropped experiments) is in git tag
`pre-reorg-2026-11-26`; code comments cite its decisions as D1–D17
(`git show pre-reorg-2026-11-26:docs/decisions.md`).

## Rules that are never bent

1. **Nothing invented.** Never write a result, a Hugging Face id, an arXiv id, an API
   signature, a licence or a coordinate format without checking the source (model card,
   official repository, paper PDF). If it cannot be checked, write `TODO(verify)` with what
   is missing.
2. **Proprietary data stays local.** No external API calls on it. No data, predictions,
   class names or metrics about it in git: they live in `*_private/` folders, which git
   ignores.
3. **Dev / test separation.** Prompts, thresholds, weights and hyper-parameters are tuned on dev
   only, then frozen before any test or mini-test run. On RF100-VL only settings shared by all
   datasets are tuned. A combination never run on dev is not reported as a result.
4. **The evaluation is frozen** (2026-11-26). Changing `src/ovannot/eval/` needs an entry in its
   `CHANGELOG.md` and a re-run of the affected pipelines.
5. **Settings are explicit.** `zero_shot` = image + class names (an LLM may rewrite the names from
   the names alone); `few_shot` = + the official 10-shot split; anything else (e.g. unlabelled
   train images) is a separate, named setting. Never put the dataset name in a prompt.
6. **Licences.** Check every checkpoint's licence before using it and record it in
   `configs/models/<name>.yaml`.
7. **Numbers come from results files.** Every reported number is read from a results JSON
   written by a script (`ovannot.rf100vl.evaluate`, `ovannot.rf100vl.recipe`, `scripts/run.py`).
   Notebooks only display them; `scripts/make_leaderboard.py` and `scripts/build_report.py`
   regenerate the leaderboard and the report.
8. **Small, atomic commits**, only when the owner asks. Log non-trivial changes in
   `improvement.txt`, open choices in `question.txt` before implementing.

## Layout

| Path | Content |
|---|---|
| `src/ovannot/rf100vl/` | RF100-VL detection: `common.py` (paths, prediction-cache format), `propose` (detectors), `names` (LLM name expansion), `mllm` (one-call MLLM boxes), `verify` (crop verifier), `tighten` (SAM 3 boxes), `finetune`, `distill`, `agent/`, `fusion`, `rescore`, `evaluate`, `recipe` (runs a pipeline's CPU steps; compiles the fusion variants), `tune_fusion` (dev grid of fusion weights), `analysis/`, `viz` (notebook figures) |
| `src/ovannot/{core,eval,models,runner,stages}/` | Shared types, frozen evaluation, model clients, the per-image runner (task 1) |
| `pipelines/` | RF100-VL: `p10_fusion/` (`sources.yaml`: every box source, how it is called, cache, cost; `variants.yaml`: named fusions; `README.md`), `p20_finetune/` and `p30_agent/` (`recipe.yaml` + `README.md`). Task 1: `cNN_*/` (`pipeline.py` + `config.yaml` + `prompts/` + `README.md` + diagram) |
| `configs/` | `models/`, `datasets/`, `experiments/` (task 1), `rf100vl/` (`lists/` evaluation sets, `names/` LLM-expanded names, `prompts/`, `agent/`) |
| `results/` | `REPORT_FULL.ipynb`, `leaderboard.md` (+ its spec `leaderboard.yaml`), `notebooks/`, `metrics/` (every results JSON), `analysis/`, `usage/` (API / subscription logs), `runs/` (task 1) |
| `scripts/` | `make_leaderboard.py`, `build_report.py`, `run.py` (task 1), `env.sh`, `budget.sh`, `slurm/` (GPU jobs), `serving/` (model servers) |
| `cache/`, `data/`, `logs/` | git-ignored: model outputs (`cache/rf100vl/{proposals,fused,verify,tight,agent_c,...}`), datasets, job logs |

## Prediction cache and recipes (RF100-VL)

- One JSON line per image in `cache/rf100vl/<dir>/<dataset>/<split>.jsonl`:
  `{"image_id": "test/42", "boxes": [[x0, y0, x1, y1], ...], "scores": [...], "labels": [...]}`;
  boxes in absolute pixels of the EXIF-transposed image, labels index the categories sorted by id.
- Every RF100-VL detection result except the agent's is a variant of ONE pipeline,
  `pipelines/p10_fusion`: box sources → weighted box fusion (per class) → optional MLLM judge.
  A source (`sources.yaml`) is the cached output of one model step (detector, MLLM, fine-tuned
  detector; optional self-fusion of LLM phrases, optional SAM 3 tightening `<source>@tight`). A
  variant (`variants.yaml`) names its sources and weights (a variant can be a source of another),
  IoU, optional `judge`, and `eval` (results JSON per evaluation set: `test`, `mt5`, `valid`).
  `python -m ovannot.rf100vl.recipe p10_fusion:<variant> [--split valid --group dev]` compiles it
  into CPU steps (`fuse`, `rescore`, `tighten`, `evaluate`) over the cache.
- `p20_finetune` and `p30_agent` keep a `recipe.yaml`: `model_steps` (GPU / API commands that fill
  the cache) and CPU `steps`; an `evaluate` step names the stored result it reproduces (`expect:`).
- Recipe options: `--work DIR` writes outputs elsewhere (stored caches are never overwritten);
  `--check` fails if a result differs from its stored file; `--store` writes the results file of an
  evaluation whose file does not exist yet; a missing prediction folder is skipped, never scored 0.
- Add a fusion: a new variant in `variants.yaml` (new model: a new source in `sources.yaml` with its
  `call`, caches per split and cost); tune weights on dev (`ovannot.rf100vl.tune_fusion`), freeze
  them in the YAML, run on test with `--store`; add rows to `results/leaderboard.yaml`; run
  `scripts/make_leaderboard.py` and `scripts/build_report.py`. A new kind of pipeline gets a folder
  `pipelines/pNN_<idea>/` with `recipe.yaml` and a `README.md` (what it does, mermaid diagram,
  `<!-- BEGIN results -->` block, how to reproduce, notes).
- Evaluation sets: dev = `valid` of the 5 dev datasets (472 images; all tuning); full test (100
  datasets); mini-tests mt5 / mt2 (5 / 2 test images per dataset) for costly models. Mini-test mAP
  is inflated and only compared on the same images; differences under 2 (mt5) / 3 (mt2) mAP are
  noise. Caveat: the dev labels are sparse (the mirror's `valid` split is a 10-shot sample, about
  1.5 boxes per image against 8.4 on test), so dev mAP penalises unlabelled objects that are found
  (`question.txt` Q5).

## Task 1 (per-image pipelines)

Copy `pipelines/_template/`; register with `@register_pipeline("<id>")` (folder name); prompts in
`prompts/*.jinja`; fill the 11 README sections and run `scripts/render_diagrams.py`; add
`configs/experiments/<id>_<dataset>_<setting>.yaml`; `uv run pytest` runs the contract tests.
`Pipeline.annotate` never raises (wrap stages in `with stage(ann, "<name>") as st:`) and keeps
per-image state local: the runner calls it from 32 threads on the same object.

## Cluster gotchas

- CPU work (recipes, evaluation, leaderboard, report): login node, `source scripts/env.sh`.
  GPU work: `sbatch scripts/slurm/<job>.sbatch` (always `--time`; jobs named `rfvl_*` are counted
  by `scripts/budget.sh`). Workers run in the vLLM container with `PYTHONPATH=src`.
- MM-GDINO must run under transformers 4.57.6
  (`SOTA_PY=$WORKING_DIR/.envs/Image_annotation__arm-container-tf457/bin/python`): 5.13 shifts its
  boxes. SAM 3 and SigLIP run in the vLLM container (transformers 5.13).
- The Qwen3.5-122B vLLM engine (tensor parallel 2) dies every 10–25 min under load: the verifier
  and MLLM jobs resume per image and refuse to write a dataset with a failed call; resubmit until
  complete. Never turn a failed call into a neutral score.
- vLLM binds with SO_REUSEPORT: two jobs on one node sharing a port split requests. The sbatch
  wrappers use `20000 + jobid % 20000`; keep that.
- `$HOME` holds 3 GB: vLLM, Triton and FlashInfer caches go to `$WORKING_DIR/.cache/`
  (`scripts/serving/launch_vllm.sh`).
- Mistral API (Mistral Large 4, GLM 5.3; public data only): the key is `MISTRAL_API_KEY` in
  `~/.vibe/.env`, read by `ovannot.rf100vl.names.mistral_key()`; never print it or pass it on a
  command line. Log every API / subscription call (`--usage-log`, `results/usage/`).

## Key commands

```bash
uv sync && uv run pytest                         # tests without GPU or network (-m gpu on the cluster)
uv run ruff check . && uv run ruff format .
source scripts/env.sh
python -m ovannot.rf100vl.recipe p10_fusion:top_tight --split valid --group dev   # a fusion on dev
python -m ovannot.rf100vl.recipe p10_fusion --work .tmp/check --check            # recompute every variant
python scripts/make_leaderboard.py && python scripts/build_report.py
bash scripts/budget.sh                           # GPU-hours and API spend since 2026-11-19
```
