# Handoff for the next agent (written 2026-11-02, rewritten 2026-11-26)

State on 2026-11-26: **no job is running**. The last round (brief of 2026-11-20, workstreams A, B,
C and the manager) ended on 2026-11-21. §2 and §3 give the numbers and the open threads; §4 the
problems to know before running anything.

Reading order:
1. [results/README.md](results/README.md): everything that was done, for a researcher who was
   not involved (2026-11-21);
2. [report/REPORT_SUPERVISORS.md](report/REPORT_SUPERVISORS.md): the one-page summary;
3. this file;
4. [BRIEF_2026-11-19.md](BRIEF_2026-11-19.md) and [BRIEF_2026-11-20.md](BRIEF_2026-11-20.md):
   protocol, evaluation sets (dev, mt5, mt2), budgets;
5. when you need details: [report/REPORT_FULL.md](report/REPORT_FULL.md), the lab notebooks
   `ws/{A,B,C}.md`, [LOG.md](LOG.md), [TEAM.md](TEAM.md), [pipeline_cards/](pipeline_cards/).

[README.md](README.md) (the dashboard) and `report/rf100vl_sota_report.ipynb` stopped on
2026-11-03; the leaderboard `../../results/leaderboard.md` is current (regenerated 2026-11-26).
Project rules are in `../../AGENTS.md` and the workspace `../../../AGENTS.md`. **Never edit an
AGENTS.md without asking the owner.**

## 1. What the owner wants

- **Repository `Image_annotation/` (package `ovannot`).** A testbed of automatic annotation
  pipelines on out-of-distribution data.
  - Task 1: classification with "none". Task 2: detection.
  - Brief: `docs/BRIEF.md`; decisions D1–D17: `docs/decisions.md`; whole-repo review against
    the literature: `docs/reports/2026-10-28_project_review.md`.
- **This folder (brief of 2026-10-31).** Reach or beat the RF100-VL state of the art
  (100 datasets, official test protocol):
  - in zero-shot and in few-shot (10-shot);
  - each in two flavours: *efficient* (small model) and *top* (best accuracy at any cost).
- **Caps.**
  - ≤ 200 B200 GPU-hours from 2026-10-31.
  - ≤ $100 on the Mistral API (GLM 5.3, Mistral Large 4); raised to $200 (hard $400) on
    2026-11-19, see `BRIEF_2026-11-19.md`.
  - Anthropic models on a very few samples only; since 2026-11-20, no Claude evaluation unless
    the owner asks (TEAM.md).
- **Added 2026-11-02.** Find ways to distil a heavy pipeline into an efficient one.
- **Deliverables.** `results/README.md` + `results/methods/*.md` + executed notebooks
  `results/notebooks/*.ipynb` (brief of 2026-11-20), and the older report notebook
  `report/rf100vl_sota_report.ipynb` (`uv run --group report python scripts/sota/make_report.py`).
  Rebuild them after any new result.
- **Owner preferences.**
  - French in chat; English in the repo.
  - Ask before any token-consuming (re)run, e.g. sub-agent benchmarks.
  - Small atomic commits on `main`, only when asked.

## 2. Where the numbers stand (2026-11-21, unchanged since)

Full test = 100 datasets, official protocol (`scripts/sota/evaluate.py`, maxDets 500); every row
has its results JSON in `results/` and is ranked in `../../results/leaderboard.md`.

Zero-shot, full test:

| Pipeline | Test mAP | Results JSON |
|---|---:|---|
| **Top:** `five` re-scored by the Qwen3.5-122B crop verifier, + Qwen3.5-122B, Mistral L4 v2 and GLM 5.3 flash v2 MLLM boxes, WBF 5:1:1:1 (dev 26.22) | **27.68** | `zs_top_q122_4way` |
| Same without the verifier (images go to the Mistral API) | 27.35 | `zs_five_q122_ml4v2_glmv2` |
| `five` + Qwen3.5-122B boxes, open models only | 24.14 | `zs_five_mllmq122` |
| `five` (WBF of 5 detector sources) | 21.56 | `zs_five` |
| `eff3` / `sam3_mx` (efficient; `sam3_mx` = one model, 0.15 GPU-s per image) | 20.07 / 18.70 | `zs_eff3`, `zs_sam3_mx` |
| Mistral L4 v2 alone (best single model) | 16.48 | `zs_mllm_ml4v2` |
| Distilled MM-GDINO-B student, τ 0.3 (separate setting: + unlabelled train images) | 16.81 | `zs_distill5q_t0.3` |
| Reproductions: SAM 3 / MM-GDINO-L (published 15.2 / 15.7) | 15.37 / 15.86 | `zs_sam3`, `zs_mmgdino_l` |

Few-shot (10-shot), full test: top `fs_bl_five` (WBF ft-B + ft-L + `five`, 2:2:1) **40.97**
against 41.9 published (FT-FSOD); efficient `fs_b_eff3_4` 37.49.

Mini-tests only (frontier models, subscription quotas; never compare with full-test numbers):
`five` + Claude Sonnet v2 + Mistral L4 = 37.24 on mt5 (`five` 27.91); GPT-5.6 agent as reviewer
of `five` (C2, merged) = 39.63 on mt2, against 37.33 for the 27.35 fusion on the same images
(inside mt2 noise). Details: `results/README.md`.

Budget (`bash budget.sh`, 2026-11-26): 80.8 / 200 GPU-hours for `rfvl_*` jobs since 2026-11-19
(plus 116.4 used 2026-10-31 → 11-03); paid API $87.78 / $200.

## 3. Open threads (no job in flight)

1. **An unlogged full-test result, 28.21.** `results/zs_five_q122_4way_tight_all_test.json`
   (written 2026-11-21 13:08 by `ws/A_4way_test.sh`): the 4-way fusion with the three MLLM
   sources tightened by SAM 3 (T-mllm, settings frozen on dev on their own). Without the
   verifier: 27.79 (`zs_five_4way_tight`). The combination was never run on dev and is in no
   log. Before claiming it: run it on dev, log it in `ws/A.md` and `LOG.md`, then add it to
   `../../results/rf100vl_sota.json`.
2. **Few-shot top + Qwen3.6-35B verifier** (dev odd half 44.79 vs 43.53): the test verify cache
   covers 25/100 datasets. It is the candidate to pass 41.9. Resubmit `verify.sbatch` (it
   resumes); per-image resume and many restart attempts are what finished the 122B (ws/A.md A2).
   The `eff3` + 9B verifier covers 73/100.
3. **Stale documents.** `results/README.md` and `results/methods/*.md` miss workstream A's final
   results (verifier, tightening, distillation; see `ws/A.md` A1–A3); the dashboard `README.md`
   and `report/rf100vl_sota_report.ipynb` stopped on 2026-11-03. Executed notebooks are
   git-ignored since 2026-11-26: rebuild them with `results/notebooks/build.py` and
   `scripts/sota/make_report.py`.
4. Distillation next steps: §5.

## 4. Known problems: read before running anything

1. **The Qwen3.5-122B engine (tensor parallel 2) dies after about 15 min under load**
   (`TimeoutError: RPC call to sample_tokens timed out` → EngineDeadError). It happened in
   every 122B test job.
   - Done so far:
     - `verify.py` returns None on failure and refuses to write a dataset with failed calls;
     - `verify.sbatch` kills this job's vLLM processes and restarts, 4 attempts.
   - Not done: the root cause. Try, in order:
     - `VLLM_EXTRA="--tensor-parallel-size 2 --disable-custom-all-reduce"`;
     - an FP8 checkpoint or `--quantization fp8` on one GPU (about 122 GB);
     - a lower `--concurrency` (96 by default);
     - more restart attempts.
   - Before 2026-11-02 this failure was **silent**: 84% of the 122B test scores were fake 0.5s.
     That test number was deleted. Dev verify caches were audited and are clean.
2. **vLLM ports.** vLLM binds with SO_REUSEPORT, so two jobs on one node sharing a port split
   requests between their servers. `verify.sbatch` uses `20000 + jobid % 20000`; keep that.
3. **Quotas and caches.** `$HOME` holds 3 GB: vLLM, Triton and FlashInfer caches are under
   the workspace `$WORKING_DIR/.cache/` (`vllm/`, `flashinfer/`), see `serving/launch_vllm.sh`. FlashInfer needs its cubins dir
   bind-mounted writable; it already is.
4. **Python environments.**
   - MM-GDINO must run under **transformers 4.57.6**
     (`SOTA_PY=/lustre/work/pdl16831/udlf0da1f/.envs/Image_annotation__arm-container-tf457/bin/python`): 5.13 shifts its
     boxes.
   - SAM 3 and SigLIP run in the vLLM container, which has transformers 5.13.
   - CPU scripts use the x86 venv `.venv-x86` from `research/rf100vl_sota/env.sh`, on the login
     node.
5. **Mistral API** (public data only, never proprietary).
   - The key is in `~/.vibe/.env` (`MISTRAL_API_KEY`); `scripts/sota/expand_names.py:mistral_key()`
     reads it. Never print it or pass it on a command line.
   - Models:
     - `mistral-large-4` (vision, **no logprobs**);
     - `zai-glm-5-3` (text only);
     - `zai-glm-5-3-flash` (vision; reasons before answering).
   - Greedy requests need `top_p: 1`; the free plan rate-limits more than about 2 parallel
     requests.
   - Cost-wise, API verification of the test (about 430k crops) is out of budget: use the API
     for text tasks.
6. **Verifier benchmark** (90 dev crops, `claude_bench/`, `scripts/sota/claude_score.py`):
   | Verifier | Accuracy | AUC |
   |---|---:|---:|
   | Claude Opus 5.5 | 0.856 | 0.917 |
   | Qwen3.5-122B | 0.800 | 0.878 |
   | GLM 5.3 flash | 0.811 | 0.860 |
   | Claude Haiku 5.5 | 0.778 | 0.833 |
   | Mistral Large 4 | 0.756 | 0.829 |

   The differences are within noise at n = 90; logprob-based scoring ranks best. Do not grow
   Anthropic usage without asking.
7. **Name expansion can mislead.** Mistral expanded ufba-425's class "26" (an FDI tooth number)
   as "no right turn sign". Code-like class names (ufba-425, Lab Imaging) stay near 0 mAP in
   zero-shot.
8. **Settings** (D4, D17).
   - zero_shot = names only; few_shot = names + 10-shot train + instructions (none
     available); described = names + descriptions (task 1).
   - Distillation on unlabelled in-domain images is a **separate setting**; label it so.
   - Transductive self-training on test images is parked: it needs the owner's approval
     (plan.md).

## 5. Distillation: state and next steps

- Code:
  - `scripts/sota/distill_labels.py` turns teacher predictions into pseudo-COCO;
  - `finetune_gdino.py` has `--train-ann DIR --select none` (label-free: no checkpoint
    selection on valid labels);
  - a dataset with no pseudo-box keeps the zero-shot weights.
- Dev result: student MM-GDINO-B **20.85** against 14.19 at init and 24.35 for the teacher. It
  beats the 3-model `eff3` (19.48) with one model at about 0.1 s per image. τ 0.35 gives 15.44:
  too few boxes.
- Full test (2026-11-21, τ 0.3, teacher = `five`:5 + Qwen3.5-122B:1 on `train` images):
  **16.81** vs 13.51 for MM-GDINO-B at init, 0.126 GPU-s per image; below `sam3_mx` (18.70).
  `results/zs_distill5q_t0.3_all_test.json`, `ws/A.md` A3.
- Next:
  1. More unlabelled images: download the full RF100-VL train splits, not only the FSOD ones.
  2. Soft labels: weight the loss by the teacher score instead of a hard τ.
  4. Distil the verifier into a small crop classifier trained on the 122B's P(yes).

  Literature is in `literature.md` § Distilling.

## 6. Other open threads (whole repo)

- **c01** (task 1, SigLIP 2 → Qwen3-VL retrieve-and-rank) says "none" far too often on
  ELEVATER: 80% of answers on eurosat and gtsrb, against about 20% of open-set images. The
  probabilities are stored in the runs, so a dev-tuned "none" rule needs no GPU.
- The evaluation was **frozen on 2026-11-26** by the owner (`question.txt` Q4,
  `src/ovannot/eval/CHANGELOG.md`). Any change to `src/ovannot/eval/` now needs a changelog entry
  and re-runs.
- **Proprietary data**: the proprietary datasets of the former Zero_shot_SIRPA project are
  wired through git-ignored `*_private/` folders. That project was deleted on 2026-11-24:
  `data/zeroshot_sirpa_private/` is now the only copy of these images (the owner handles the
  backup; check with them before touching it), and the old
  repo (git bundle), results and logs are in its `legacy/` folder (see `legacy/README.md`).
  - Runs: `results/runs_private/`. Comparison with the old project:
    `results/leaderboard_private/comparison_zeroshot_sirpa.md` (metrics there only, never in a
    versioned file).
  - Never send these images to an API, never put their names or metrics in git.
- **Versioning.** The SOTA-hunt work was committed on 2026-11-26. Not versioned on purpose:
  executed notebooks, analysis images, the `claude_bench/crops/` images and the debug probes of
  `scripts/sota/tmp/` (its two scripts behind reported numbers are versioned); see `.gitignore`. Commit only when the owner asks, in small atomic commits.
