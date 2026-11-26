# RF100-VL zero-shot object detection: what was done, results, limits

This page is for a researcher who was not involved. It summarises every pipeline tried on RF100-VL
in zero-shot (2026-10-28 → 2026-11-21; refreshed 2026-11-21 with workstream B's round 2). It gives the results, the limits and the costs, and points
to:

- one page per method group (`methods/`);
- one executed notebook per group (`notebooks/`). The notebooks **show** predictions and failure
  modes on real test images.

The detailed source of truth is [`../report/REPORT_FULL.md`](../report/REPORT_FULL.md). Every number
here comes from a results JSON in this folder, produced by `scripts/sota/evaluate.py`.

> **Update 2026-11-26.** Workstream A finished after this page was last refreshed; its final
> full-test results are not yet in the sections below (details: `../ws/A.md` A1–A3):
> - the Qwen3.5-122B crop verifier now covers the test set: `five` + verifier = 23.20
>   (`zs_top_q122`), and the verifier on the 4-way fusion gives **27.68** (`zs_top_q122_4way`, the
>   current best zero-shot; dev 26.22);
> - SAM 3 box tightening of MLLM boxes: Qwen3.5-122B alone 15.13 → 16.94 on the full test; no gain
>   on fused outputs;
> - distilled MM-GDINO-B student: 16.81 on the full test (`zs_distill5q_t0.3`).
>
> So "The verifier has no test number" and "Distilled student: pending" in §§ below are outdated.

## Headline

| | mAP | Where |
|---|---:|---|
| Best published zero-shot (MM-GDINO-L) | 15.7 | literature |
| Our 5-detector fusion `five` | 21.56 | full test |
| Best open-models-only pipeline: `five` + Qwen3.5-122B boxes (no API, no labels) | 24.14 | full test |
| **Our best zero-shot: `five` + Qwen3.5-122B + Mistral L4 v2 + GLM 5.3 v2 boxes** (WBF 5:1:1:1; images go to the Mistral API) | **27.35** (AP50 45.85) | full test |
| Our 10-shot reference (`fs_bl_five`) / best published 10-shot | 40.97 / 41.9 | full test |
| `five` + Claude Sonnet 5.5 boxes (one call per image) | 35.88 (vs `five` 27.91) | mini-test mt5 |
| `five` + Sonnet v2 + Mistral L4 v2 boxes (5:5:1) | 37.24 (+1.4 over 35.88: inconclusive) | mini-test mt5 |
| Claude Sonnet agent with SAM 3 tools | 35.64 (vs `five` 30.93) | 187 mt2 images |

1. **Detectors and frontier MLLMs make opposite errors.**
   - Detectors find the boxes but rank them badly.
   - MLLMs rank well but give few, loose boxes.
   - Their simple box fusion (WBF) is the best pipeline everywhere it was run, and stacking
     several cheap MLLM sources keeps adding (21.56 → 24.14 → 25.77 → 26.52 → 27.35 on the full
     test).
2. **The task is far from saturated.** If `five`'s own boxes were scored perfectly, it would reach
   45.0 mAP. The limits, in order: **ranking** > **box conventions** > **naming** > **recall**.
3. **Agents add little over a one-call fusion.**
   - The best agent variant is a reviewer of `five`'s candidates (C2).
   - Strong agents barely use their tools.

## 1. Task, dataset, protocol

**RF100-VL.** 100 public Roboflow detection datasets in 7 domains: Aerial, Document, Flora/Fauna,
Industrial, Lab Imaging, Misc, Sport.

- Test split: 14,446 images and 121,975 boxes.
- Class names are the annotators' own: codes (`L1-L2`, tooth numbers `11`…`48`), jargon,
  abbreviations, other languages (`peix`, `taca`), near-synonyms.

**Task (zero-shot).** Given an image and the dataset's class names, output boxes, labels and
scores.

- A model never sees the dataset name, the split, file paths, labels or other images.
- Exception: the distillation setting, which uses unlabelled train images.

**Metric.** COCO mAP@[.50:.95] with **maxDets 500**:

- averaged over the classes of a dataset, then over the 100 datasets;
- AP50 is also reported;
- "held-out" = the 95 non-dev datasets.

**Evaluation sets.** They are fixed for every pipeline (lists in `../lists/`).

| Set | Images | Use |
|---|---:|---|
| dev = `valid` split of 5 dev datasets (ufba-425, apoce-aerial…, 2024-frc, into-the-vale, paper-parts) | 472 | **all tuning** (prompts, weights, thresholds) |
| dev10 / dev50 | 10 / 50 | tuning of expensive pipelines (MLLMs, agents) |
| full test, 100 datasets | 14,446 | cheap pipelines |
| mt10 ⊃ mt5 ⊃ mt2 (10 / 5 / 2 seeded test images per dataset) | 1000 / 500 / 200 | expensive pipelines |

**How to read mini-test numbers** (`../analysis/ANALYSIS.md`):

- They rank pipelines like the full test (Spearman 0.98 over 1,000 redraws).
- They are **inflated**, by +4.7 to +7.5 mAP on mt5 depending on the pipeline. So they are never
  comparable with full-test or published numbers.
- Differences under **2 mAP on mt5** or **3 on mt2** are inconclusive.
- Runs cut by a usage limit are compared only on exactly the same images.

**Rules applied to every pipeline:**

- tuning on dev only, then frozen;
- every API or subscription call logged (`../api_usage.jsonl`, `../subscription_usage.jsonl`);
- every GPU job named `rfvl_*` and counted by `../budget.sh`.

## 2. Pipelines (short)

| Group | Pipelines | Idea in one line | Method page | Notebook |
|---|---|---|---|---|
| Detectors & fusions | SAM 3, MM-GDINO-L/B, `sam3_mx`, `eff3`, `five` | Open-vocabulary detectors prompted with the class names, or with LLM-expanded visual phrases (`_mx`), fused by weighted box fusion (WBF) | [methods/detectors_fusions.md](methods/detectors_fusions.md) | [01](notebooks/01_detectors_fusions.ipynb) |
| MLLM alone | Claude Sonnet / Opus 5.5, GPT-5.6, GLM 5.3 flash, Mistral Large 4, Qwen3-VL-30B, Qwen3.5-122B / 9B | One call per image: image + class names → JSON boxes with a confidence | [methods/mllm_alone.md](methods/mllm_alone.md) | [02](notebooks/02_mllm_alone.ipynb) |
| `five` + MLLM | `five` + each MLLM; `eff3` + Qwen 9B | WBF of the detector fusion with the MLLM's boxes; the MLLM confidence re-ranks | [methods/five_plus_mllm.md](methods/five_plus_mllm.md) | [03](notebooks/03_five_plus_mllm.ipynb) |
| Verifier | Qwen3.5-122B crop verifier; MLLM set-verifier (pending) | Ask an MLLM whether each top box is right; combine P(yes) with the detector score | [methods/verifier.md](methods/verifier.md) | [04](notebooks/04_verifier.ipynb) |
| Agents | Claude Sonnet, GPT-5.6, Qwen3.6-35B; C1 (from scratch), C2 (reviewer of `five`) | Sandboxed model with SAM 3 `detect` / `zoom` / `show_boxes` / `submit` tools over MCP | [methods/agents.md](methods/agents.md) | [05](notebooks/05_agents.ipynb) |
| Distillation | MM-GDINO-B student | Fine-tune MM-GDINO-B per dataset on the best pipeline's pseudo-labels of unlabelled train images | [methods/distillation.md](methods/distillation.md) | [06](notebooks/06_distillation.ipynb) |
| Failure atlas | all | Images of every failure mode across pipelines | – | [07](notebooks/07_failure_modes.ipynb) |

Each method page gives:

- how it works;
- the prompt, verbatim;
- what the model has in context for one image;
- tools and sandbox;
- calibration;
- evaluation data;
- results;
- the distribution over the 100 datasets;
- failure modes;
- cost.

## 3. Results

### 3.1 Full test (100 datasets, 14,446 images)

| Pipeline | Kind | mAP | AP50 | Aerial | Doc | Flora | Indus. | Lab | Misc | Sport | median ds | # ds < 1 | GPU-s/img | Results JSON |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| SAM 3 | detector | 15.37 | 26.34 | 22.1 | 11.6 | 24.3 | 10.7 | 2.9 | 18.0 | 12.8 | 7.6 | 19 | 0.101 | `zs_sam3_all_test` |
| MM-GDINO-L | detector | 15.86 | 25.19 | 22.1 | 8.0 | 28.4 | 10.4 | 2.1 | 18.2 | 13.3 | 10.6 | 18 | 0.217 | `zs_mmgdino_l_all_test` |
| MM-GDINO-B | detector | 13.51 | 21.51 | 19.6 | 7.7 | 24.0 | 7.9 | 1.7 | 15.6 | 12.7 | 7.0 | 18 | 0.126 | `zs_mmgdino_b_all_test` |
| `sam3_mx` | detector + LLM names | 18.70 | 31.81 | 23.3 | 15.5 | 30.0 | 13.4 | 3.5 | 20.5 | 20.0 | 13.5 | 11 | 0.152 | `zs_sam3_mx_all_test` |
| `eff3` | WBF of 3 | 20.07 | 33.56 | 25.9 | 18.3 | 32.3 | 14.0 | 4.0 | 21.3 | 19.7 | 15.5 | 10 | 0.379 | `zs_eff3_all_test` |
| `five` | WBF of 5 | 21.56 | 35.05 | 27.9 | 18.5 | 35.1 | 14.9 | 4.4 | 22.5 | 21.8 | 17.1 | 9 | 0.842 | `zs_five_all_test` |
| Qwen3.5-122B alone | MLLM | 15.13 | 27.37 | 14.3 | 11.3 | 27.5 | 11.0 | 3.4 | 16.8 | 12.0 | 10.9 | 14 | 0.66 | `zs_mllm_q122_all_test` |
| Qwen3.5-9B alone | MLLM | 11.98 | 22.10 | 12.5 | 9.8 | 22.6 | 8.8 | 1.1 | 12.1 | 8.8 | 8.7 | 20 | 0.24 | `zs_mllm_q9_all_test` |
| `eff3` + Qwen3.5-9B | fusion | 21.62 | 36.05 | 28.0 | 20.0 | 34.5 | 15.5 | 4.0 | 23.0 | 20.2 | 17.3 | 10 | 0.62 | `zs_eff3_mllmq9_all_test` |
| `five` + Qwen3.5-122B | fusion | 24.14 | 39.45 | 29.3 | 22.0 | 38.4 | 18.2 | 5.8 | 25.1 | 22.9 | 19.9 | 7 | 1.50 | `zs_five_mllmq122_all_test` |
| Mistral L4 v2 alone (round 2) | MLLM (API) | 16.48 | 31.72 | 16.4 | 17.9 | 25.0 | 10.9 | 7.9 | 19.5 | 13.0 | 13.7 | 3 | – ($0.0045) | `zs_mllm_ml4v2_all_test` |
| GLM 5.3 flash v2 alone (round 2) | MLLM (API) | 13.07 | 26.21 | 8.7 | 10.9 | 23.0 | 10.5 | 3.5 | 15.0 | 12.3 | 9.9 | 10 | – ($0.0012) | `zs_mllm_glmv2_all_test` |
| `five` + ML4 v2 (5:1) | fusion | 25.77 | 43.24 | 30.5 | 25.6 | 38.4 | 19.2 | 9.4 | 27.4 | 24.2 | 21.5 | 4 | 0.84 + API | `zs_five_mllmml4v2_all_test` |
| `five` + Q122 + ML4 v2 (5:1:1) | fusion | 26.52 | 44.22 | 31.1 | 26.0 | 39.5 | 20.5 | 8.8 | 28.2 | 25.3 | 22.2 | 3 | 1.50 + API | `zs_five_q122_ml4v2_all_test` |
| **`five` + Q122 + ML4 v2 + GLM v2 (5:1:1:1)** | fusion | **27.35** | 45.85 | 30.9 | 27.2 | 40.0 | 21.7 | 9.4 | 29.4 | 26.8 | 23.0 | 3 | 1.50 + API | `zs_five_q122_ml4v2_glmv2_all_test` |
| *10-shot `fs_bl_five`* | few-shot | *40.97* | 62.72 | 42.3 | 37.7 | 45.7 | 44.1 | 25.5 | 43.5 | 41.6 | 39.8 | 0 | – | `fs_bl_five_all_test` |

- Distributions: `../report/dist_fulltest.json`, `../report/dist_docs.json`, `../report/dist_docs_b2.json`.
- "v2" = prompt v2 (class names as a JSON list), `--effort low`, lenient label parse (§3.2).
  Fusion weights frozen on the full dev set; WBF IoU 0.7. Card: `../pipeline_cards/five_q122_ml4v2.md` (§13).

### 3.2 Mini-test mt5 (500 images): one MLLM call per image, alone and fused with `five`

| MLLM | Alone mAP | Alone AP50 | `five` + MLLM | Δ vs `five` | W | median ds (fused) | # ds < 1 (fused) | Cost/image |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| (SAM 3) | 20.19 | 32.07 | – | – | – | – | – | 0.10 GPU-s |
| (`five`) | 27.91 | 42.35 | – | – | – | 24.5 | 6 | 0.84 GPU-s |
| **Claude Sonnet 5.5** | **29.73** | 47.47 | **35.88** | **+8.0** | 5 | 34.9 | 2 | $0.011 (API-equiv.) |
| GPT-5.6 | 20.71 | 37.83 | 31.41 | +3.5 | 1 | 29.8 | 3 | subscription |
| GLM 5.3 flash | 17.32 | 32.35 | 30.74 | +2.8 | 1 | 25.5 | 3 | $0.0009 |
| Mistral Large 4 | 22.33 | 38.07 | 33.88 | +6.0 | 1 | 30.4 | 2 | $0.0035 |
| Qwen3-VL-30B-A3B | 19.22 | 31.92 | 29.66 | +1.8 | 1 | 23.7 | 6 | GPU |
| Qwen3.5-122B-A10B | 22.16 | 35.79 | 31.68 | +3.8 | 1 | 27.7 | 5 | 0.66 GPU-s |
| Qwen3.5-9B | 18.55 | 30.76 | 29.13 | +1.2 | 1 | 24.8 | 6 | 0.24 GPU-s |

- **Claude Opus 5.5** was stopped by the owner at 463 of the 500 images. On those 463 images:

  | Pipeline | mAP |
  |---|---:|
  | Opus alone | **32.98** |
  | Sonnet alone | 29.38 |
  | `five` | 27.96 |
  | `five` + Opus | **37.92** |

  Results: `B/summary_B_opus_done_mt5.json`.
- W = weight of the MLLM source against `five`:5, chosen on dev.
- **Round 2 (workstream B), prompt v2.** v1 joined the class names into one quoted string, and
  some models answered that string as the label, so whole datasets were dropped. v2 sends the names
  as a JSON list. Mistral L4 also runs with `--effort low` and every parse is `--lenient`.

  | Pipeline (mt5) | mAP | was (v1) |
  |---|---:|---:|
  | Sonnet v2 alone | 30.83 | 29.73 |
  | Mistral L4 v2 alone | 22.88 | 22.33 |
  | `five` + Sonnet v2 (W 5) | 36.18 | 35.88 |
  | **`five` + Sonnet v2 + ML4 v2 (5:5:1)** | **37.24** | 35.88 (`five` + Sonnet v1) |
  | `five` + Q122 + ML4 v2 + GLM v2 | 35.05 | – |

  - Bug datasets (Sonnet, mt5): peixos-fish 0 → 27.3, orgharvest 0 → 10.8, train 0 → 3.8.
  - The overall v1 → v2 gains are under the 2-mAP bar (inconclusive). The fix is real on the
    datasets it targets.
  - Results: `B/B2_*_mt5_all_test.json`, `zs_*ml4v2*_mt5_all_test.json`.
- Results: `B/summary_mt5.json`, `../report/dist_mt5.json`.

### 3.3 Agents (sandboxed model + SAM 3 tools; mini-test subsets)

| Agent | Variant | Images | Agent | `five` same images | SAM 3 same images |
|---|---|---|---:|---:|---:|
| Claude Sonnet 5.5 | C1 from scratch | 187 mt2 | **35.64** | 30.93 | 23.45 |
| Claude Sonnet 5.5 | C2 reviewer, merged with `five` | 183 of the same | **37.49** | 30.93 | 23.45 |
| (one Sonnet call + `five`, WBF) | – | same 187 | **38.6** | 30.9 | 23.4 |
| GPT-5.6 | C1 / C2 merged | 56 mt2 | 42.36 / 47.16 | 40.54 | 28.24 |
| Qwen3.6-35B-A3B (open) | C1t from scratch | 500 mt5 | 23.49 | 27.91 | 20.19 |
| Qwen3.6-35B-A3B (open) | C2 merged | 191 mt5 | 37.81 | 36.87 | 26.32 |

- The 38.6 row comes from `../analysis/failures/mt2sonnet.json`.
- The GPT subset is far too small to rank models.

### 3.4 Efficiency (full test; mAP against B200 GPU-seconds per image, inference only)

| Pipeline | mAP | GPU-s/img | Pareto front? |
|---|---:|---:|---|
| SAM 3 | 15.37 | 0.101 | yes |
| `sam3_mx` | 18.70 | 0.152 | yes |
| `eff3` | 20.07 | 0.379 | yes |
| `eff3` + Qwen 9B | 21.62 | 0.62 | yes |
| `five` | 21.56 | 0.842 | no |
| `five` + Qwen 122B | 24.14 | 1.50 | yes (top without API) |
| `five` + Q122 + ML4 v2 + GLM v2 | **27.35** | 1.50 + $0.0057 API | yes (top) |

Recommendation:

- `sam3_mx` when cost matters;
- `five` + Qwen 122B for accuracy without any API;
- `five` + Q122 + ML4 v2 + GLM v2 (27.35; about $80 of API calls for the 14,446 test images) if
  images may go to an API. `five` + ML4 v2 alone already gets 25.77.

## 4. What limits performance

Oracle study of `five` on the full test (`../analysis/ANALYSIS.md`):

| `five`, full test | mAP |
|---|---:|
| as is | 21.56 |
| oracle labels | 28.3 (+6.7) |
| oracle boxes (snapped to GT) | 35.0 (+13.5) |
| oracle scores (TP 1, FP 0) | **45.0 (+23.5)** |
| boxes + scores | 83.7 |

1. **Ranking/scoring.**
   - The right boxes are buried under about 39 background false positives per ground-truth box.
   - MLLMs help here: the fusions and the verifier work mainly by re-ranking, and C2 is a
     re-scorer.
2. **Box extent / annotation conventions.**
   - AP50 35.1 against mAP 21.6.
   - In 19 datasets the top boxes are more than twice the ground-truth size (whole car instead of
     the logo, field instead of the pylon).
   - Zero-shot, a model cannot know the convention.
3. **Naming.** Code-like names score 0.2 class AP zero-shot (26.3 with 10 shots).
4. **Recall.** 86% of the boxes are already found by some zero-shot source. It is lowest in Lab
   Imaging (50% same-class) and Document (68%).

Images of every failure mode: [`notebooks/07_failure_modes.ipynb`](notebooks/07_failure_modes.ipynb).
Text: [`../analysis/failures/FAILURES.md`](../analysis/failures/FAILURES.md).

## 5. Limits and caveats

- **Mini-test only for the frontier models.** "Sonnet alone > `five`" holds on mt5 and mt2 but was
  not checked on the full test. Inflation differs between a few-box MLLM and a dense detector.
- **Partial coverage** (compared only on the same images):
  - Claude Opus (MLLM), the Claude agents and the GPT agent were stopped by the owner or by
    usage limits;
  - the Qwen C2 agent stopped at 191/500 images.
- **The verifier has no test number.**
  - vLLM engine deaths left 72/100 test datasets verified.
  - An earlier test run was silently void and was deleted. Do not use
    `cache/sota/fused/five_q122/*/test.jsonl`.
- **Distilled student:** the full-test score is pending.
- **Prompt bug (fixed in round 2).** Prompt v1 joined the class names into one string, so whole
  datasets were lost (peixos-fish, orgharvest, …). Prompt v2 (JSON list) fixes it. The round-1 rows
  above (Claude, GPT, Qwen, v1 Mistral/GLM) still use v1.
- **Ideas dropped in round 2** (workstream B, `../ws/B.md`):
  - 2×2 tiling for dense images: +0.35 on mt5, inside the noise, for 2× the calls;
  - MLLM set-verifier of `five`'s candidates: +1.2 on dev50, but nothing once MLLM boxes are fused;
  - MLLM-guided re-scoring of `five` (keep `five`'s boxes, re-score them): +0.9 on dev, −1.25 on test.
- **Not done:**
  - a full-test run of any API or subscription MLLM;
  - few-shot variants of the agents.

## 6. Costs (since 2026-11-19; `bash ../budget.sh`)

| Resource | Used at the time of REPORT_FULL | Cap | Main items |
|---|---:|---:|---|
| B200 GPU-hours | 37.9 (68.6 on 2026-11-21) | 200 | Qwen 122B/9B boxes (test + train); verifier retries (≈ 15 GPU-h, mostly lost); agent servers; distillation (≈ 12) |
| Paid API (Mistral key) | $3.14 ($87.78 on 2026-11-21, after round 2) | $200 | Mistral L4 mt5 $1.77; GLM 5.3 flash mt10 $0.94; calibration |
| Anthropic subscription | ≈ $30 API-equivalent (+ $6.05 in round 2) | – | Sonnet mt5, Opus 463 images, agents on mt2 |
| OpenAI subscription | 19.7 M input tokens | until the limit | GPT mt5, GPT agents on mt2 |

## 7. Notebooks (executed, outputs saved)

| Notebook | Shows |
|---|---|
| [00_overview](notebooks/00_overview.ipynb) | headline tables from the JSONs, per-dataset distributions, the same 7 test images (7 domains) across the main pipelines, oracle plot |
| [01_detectors_fusions](notebooks/01_detectors_fusions.ipynb) | name-expansion prompt and examples, dev ladder that built `five`, full-test tables / per-domain / per-dataset scatter, images, failure modes (extent, naming, hopeless) |
| [02_mllm_alone](notebooks/02_mllm_alone.ipynb) | prompt, coordinate calibration, mt5 / Opus / full-test tables, every MLLM on the same images, loose boxes at IoU 0.75, dense images, prompt bug with raw answers, naming wins |
| [03_five_plus_mllm](notebooks/03_five_plus_mllm.ipynb) | W calibration curve, full test and mt5 tables, per-dataset gains, detector vs MLLM vs fusion images; round 2: multi-source fusion (new best), prompt bug v1 vs v2 with raw answers and boxes |
| [04_verifier](notebooks/04_verifier.ipynb) | verifier question, dev results, P(yes) for true and false positives, before/after re-scoring on test images |
| [05_agents](notebooks/05_agents.ipynb) | prompts, same-image result tables, behaviour stats, three agents' transcripts on one image plus their boxes, more images, failure modes |
| [06_distillation](notebooks/06_distillation.ipynb) | τ calibration, pseudo-labels vs real labels on train images, student vs `eff3` / `five` on dev images |
| [07_failure_modes](notebooks/07_failure_modes.ipynb) | atlas: opposite errors, loose boxes, wrong extent (pylon, water-meter, stomata), code names (mahjong, ufba-425), dense images (football), prompt bug (peixos-fish, orgharvest), agent behaviour, hopeless datasets (canalstenosis, xray) |

**Colours in every image:**

- ground truth: green;
- true positive at IoU 0.5 with the right class: blue;
- right place, wrong class: orange;
- false positive: red.

Each pipeline shows its top-N boxes, where N = the number of ground-truth boxes.

**Rebuild** (login node, CPU only, about 1 min; no model is called):

```bash
.venv-x86/bin/python research/rf100vl_sota/results/notebooks/build.py           # all
.venv-x86/bin/python research/rf100vl_sota/results/notebooks/build.py 05_agents # one
```

- `notebooks/build.py` holds the cells.
- `notebooks/viz.py` holds the loading and plotting code (prediction folders in `viz.PIPES`).
- Each notebook is under about 1 MB (JPEG figures at 80 dpi).

## 8. Pending / to refresh (round of 2026-11-20)

| Workstream | Work | Notes |
|---|---|---|
| A (GPU levers) | SAM 3 box tightening of MLLM / agent / fused boxes; the 122B verifier finished on the test set; the distilled student scored; recombination of the winners on the full test | [`../ws/A.md`](../ws/A.md) |
| B (MLLM levers) | **done (2026-11-21), included above**: prompt v2, effort low, lenient parse and multi-source WBF kept; tiling, set-verifier and guided re-scoring dropped | [`../ws/B.md`](../ws/B.md) |

- Every notebook ends with a "Pending / to refresh" cell. It lists every results JSON written after
  the build cutoff, so a rebuild already shows new numbers.
- This README and the method pages will be refreshed by workstream C when A and B report.

## 9. Where things are

| What | Path |
|---|---|
| Results JSONs | `research/rf100vl_sota/results/` (`B/`, `C/`, top level) |
| Predictions | `cache/sota/{proposals,fused,agent_c,verify}/<name>/<dataset>/<split>.jsonl` (xyxy pixels, scores, labels = index into categories sorted by id) |
| Agent transcripts | `cache/sota/agent_c/<tag>/transcripts/` (`*.tools.jsonl` = MCP tool log), `records.jsonl` |
| Prompts | `scripts/sota/prompts/`, `research/rf100vl_sota/agent_c/prompts/`, `scripts/sota/expand_names.py`, `scripts/sota/verify.py` |
| Full report / short story | `../report/REPORT_FULL.md`, `../STORY.md` |
| Limits analysis | `../analysis/ANALYSIS.md`, `../analysis/failures/FAILURES.md` |
| Pipeline cards | `../pipeline_cards/` |
| Lab notebooks | `../ws/{A,B,C}.md`, `../LOG.md` |
