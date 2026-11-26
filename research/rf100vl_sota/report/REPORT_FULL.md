# RF100-VL zero-shot detection: pipelines, results and limits (full report)

Version of 2026-11-20, 15:30. Brief of 2026-11-19 (`../BRIEF_2026-11-19.md`). Every number below
comes from a results JSON in `../results/` produced by `scripts/sota/evaluate.py` (paths given).
Still running when this was written: the distilled student on the 100 test datasets (§3.9).
Stopped for good: everything with Claude, on the owner's order. Stopped by the GPT
subscription's usage limit: the GPT agent.

> **Round-2 update (2026-11-21).** The new full-test best is **27.35 mAP** (AP50 45.85):
> `five`:5 + Qwen3.5-122B:1 + Mistral L4 v2:1 + GLM 5.3 v2:1, fused by WBF at IoU 0.7. The
> weights were chosen on dev; the results file is `zs_five_q122_ml4v2_glmv2_all_test.json`.
> - **Prompt v2:** class names are sent as a JSON list. This fixes the joined-name bug of §4.
> - **Mistral L4 v2 alone** scores 16.48 on the full test.
> - **On mt5:** Sonnet v2 alone scores 30.83, and `five` + Sonnet v2 + ML4 scores 37.24.
> - **Dropped:** tiling, the MLLM set-verifier and guided re-scoring.
> - **Details:** `../results/README.md`, `../results/methods/five_plus_mllm.md` §5b,
>   `../ws/B.md` and `../pipeline_cards/five_q122_ml4v2.md`.
> - The sections below still describe round 1. They will be revised once WS-A (box tightening,
>   verifier, distilled student) finishes.

---

## 0. Headline

1. **Best zero-shot pipeline on the full test: 24.14 mAP** (`five` + Qwen3.5-122B boxes, WBF).
   It uses no labels and no API, and runs on open models. The best published zero-shot result
   is 15.7 (MM-GDINO-L); our 5-detector fusion `five` gets 21.56. The 10-shot state of the art is
   41.9, and our own 10-shot pipeline gets 40.97.
2. **The task is far from saturated.** If `five`'s own boxes were scored perfectly, it would
   reach 45.0 mAP. With perfect scores and boxes snapped to the ground truth, 83.7. The main
   limit is **ranking/scoring** (about 39 background false positives per ground-truth box). Next
   come **box conventions** (what the annotators boxed), then **naming** (code-like class names
   score 0.2 AP), and last **recall** (86% of objects are already found by some zero-shot
   source).
3. **Frontier MLLMs help most as a second source next to detectors, not alone.** All numbers
   below are mt5, a 500-image mini-test, so they are inflated and can only be compared with
   each other:
   - Claude Sonnet 5.5 alone, one call per image: 29.7, against 27.9 for `five`.
   - `five` + Sonnet: **35.9** (+8.0 over `five`).
   - `five` + Mistral Large 4: 33.9.
   - `five` + Qwen3.5-122B (open): 31.7.
4. **Agents with SAM 3 tools beat SAM 3 by a wide margin, and beat `five` a little.** These
   are mini-test subsets with partial coverage:
   - Claude Sonnet agent, from scratch: 35.6, against 30.9 for `five` and 23.5 for SAM 3, on the
     same 187 mt2 images.
   - The reviewer variant, which re-scores `five`'s candidates, gets 37.5.
   - Open Qwen3.6-35B agent, from scratch: 23.5 on mt5, against 20.2 for SAM 3 and 27.9 for
     `five`.
5. **Most efficient pipelines** (full test, mAP at B200 GPU-seconds per image):

   | Pipeline | mAP | GPU-s/image |
   |---|---:|---:|
   | SAM 3 | 15.4 | 0.10 |
   | SAM 3 + LLM-expanded names | 18.7 | 0.15 |
   | `eff3` (3 detector sources) | 20.1 | 0.38 |
   | `eff3` + Qwen3.5-9B boxes | 21.6 | 0.62 |
   | `five` + Qwen3.5-122B boxes | 24.1 | 1.50 |

   A distilled single MM-GDINO-B (0.13 GPU-s/image) is running.
6. **Spend so far:**
   - GPU: 37.9 of 200 B200-hours.
   - Paid API: $3.14 of the $200 target.
   - Claude subscription: about $30 at API-list prices.
   - OpenAI subscription: about 19.7 M input tokens, until its usage limit was hit.

---

## 1. Task, dataset and protocol

### 1.1 RF100-VL

- **Content:** 100 public Roboflow object-detection datasets, grouped into 7 domains:
  - Aerial;
  - Document;
  - Flora/Fauna;
  - Industrial;
  - Lab Imaging;
  - Misc;
  - Sport.
- **Test split:** 14,446 images and 121,975 boxes.
- **Class names:** each dataset's own, as its annotators wrote them. Many are codes (tooth
  numbers, `L1-L2`), jargon, abbreviations, other languages, or near-synonyms.
- **Task (zero-shot):** given an image and the dataset's class names, output boxes, labels and
  scores.

### 1.2 Metric

- Official COCO mAP@[.50:.95], **maxDets 500**, averaged over the classes of a dataset, then
  over the 100 datasets. Computed with `scripts/sota/evaluate.py` (pycocotools).
- **AP50** is also reported.
- **"Held-out"** = the 95 non-dev datasets.
- Per-domain means are over the datasets of each domain.

### 1.3 Evaluation sets (fixed for every pipeline)

| Set | What | Images | Use |
|---|---|---:|---|
| dev | `valid` split of 5 dev datasets: ufba-425, apoce-aerial…, 2024-frc, into-the-vale, paper-parts | 472 | **all tuning** (prompts, weights, thresholds) |
| dev10 / dev50 | 2 / 10 dev images per dev dataset | 10 / 50 | tuning of the expensive pipelines (MLLM, agents) |
| full test | `test` split, 100 datasets | 14,446 | cheap pipelines |
| mt10 ⊃ mt5 ⊃ mt2 | 10 / 5 / 2 test images per dataset, seeded per dataset (`lists/mt*_test.json`) | 1000 / 500 / 200 | expensive pipelines |

How to read the mini-tests (workstream D, `analysis/ANALYSIS.md`):

- **Ranking agrees with the full test:** over 1,000 redraws, the mini-test ranks the full-test
  pipelines with Spearman 0.98.
- **Paired noise:** the 95% band of a paired difference is ±1.3 mAP on mt5 and ±2.0 on mt2.
- **Inflation:** mini-test mAP is higher than full-test mAP, because classes absent from the few
  images drop out. The amount depends on the pipeline: +4.7 to +7.5 on mt5.
- **Rule used here:** differences under 2 mAP on mt5, or under 3 on mt2, are **inconclusive**.
- Mini-test mAP is **never** comparable to full-test or published numbers.
- Pipelines with partial coverage, i.e. runs cut by a usage limit, are compared only with
  references scored on **exactly the same images** (subset lists in `agent_c/lists/`, `lists/`).

### 1.4 Rules applied to every pipeline

- **Zero-shot:** a model sees only the image and the class names, never the dataset name, the
  split, file paths, labels or other images.
- **Tuning:** on dev only, then frozen before any test or mini-test run.
- **Data:** proprietary data never goes to an API (RF100-VL is public).
- **Logging:** every API or subscription call is logged (`api_usage.jsonl`,
  `subscription_usage.jsonl`); every GPU job is named `rfvl_*` and counted by `budget.sh`.

---

## 2. Results at a glance

### 2.1 Full test (100 datasets, 14,446 images)

| Pipeline | Kind | mAP | AP50 | Aerial | Doc | Flora | Indus. | Lab | Misc | Sport | GPU-s/img | Results JSON |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| SAM 3 | detector | 15.37 | 26.34 | 22.1 | 11.6 | 24.3 | 10.7 | 2.9 | 18.0 | 12.8 | 0.101 | `zs_sam3_all_test.json` |
| MM-GDINO-L | detector | 15.86 | | | | | | | | | 0.217 | `zs_mmgdino_l_all_test.json` |
| MM-GDINO-B | detector | 13.51 | | | | | | | | | 0.126 | `zs_mmgdino_b_all_test.json` |
| SAM 3 + Mistral-expanded names | detector + LLM names | 18.70 | | | | | | | | | 0.152 | `zs_sam3_mx_all_test.json` |
| `eff3` | WBF of 3 sources | 20.07 | | | | | | | | | 0.379 | `zs_eff3_all_test.json` |
| `five` | WBF of 5 sources | 21.56 | 35.05 | 27.9 | 18.5 | 35.1 | 14.9 | 4.4 | 22.5 | 21.8 | 0.842 | `zs_five_all_test.json` |
| Qwen3.5-122B alone | MLLM, 1 call/image | 15.13 | 27.37 | 14.3 | 11.3 | 27.5 | 11.0 | 3.4 | 16.8 | 12.0 | 0.66 | `zs_mllm_q122_all_test.json` |
| Qwen3.5-9B alone | MLLM, 1 call/image | 11.98 | 22.10 | 12.5 | 9.8 | 22.6 | 8.8 | 1.1 | 12.1 | 8.8 | 0.24 | `zs_mllm_q9_all_test.json` |
| `eff3` + Qwen3.5-9B boxes | fusion | 21.62 | 36.05 | 28.0 | 20.0 | 34.5 | 15.5 | 4.0 | 23.0 | 20.2 | 0.62 | `zs_eff3_mllmq9_all_test.json` |
| **`five` + Qwen3.5-122B boxes** | fusion | **24.14** | 39.45 | 29.3 | 22.0 | 38.4 | 18.2 | 5.8 | 25.1 | 22.9 | 1.50 | `zs_five_mllmq122_all_test.json` |
| *10-shot reference (`fs_bl_five`)* | few-shot | *40.97* | 62.72 | 42.3 | 37.7 | 45.7 | 44.1 | 25.5 | 43.5 | 41.6 | – | `fs_bl_five_all_test.json` |
| *Published zero-shot best (MM-GDINO-L)* | | *15.7* | | | | | | | | | | literature |
| *Published 10-shot best* | | *41.9* | | | | | | | | | | literature |

Distribution over the 100 datasets (`report/dist_fulltest.json`):

| Pipeline | min | p10 | median | p90 | max | # datasets < 1 mAP |
|---|---:|---:|---:|---:|---:|---:|
| SAM 3 | 0.0 | 0.0 | 7.6 | 38.2 | 75.4 | 19 |
| `five` | 0.0 | 1.2 | 17.1 | 49.6 | 77.8 | 9 |
| Qwen3.5-122B alone | 0.0 | 0.4 | 10.9 | 36.1 | 67.3 | 14 |
| Qwen3.5-9B alone | 0.0 | 0.1 | 8.7 | 28.8 | 60.6 | 20 |
| `five` + Qwen3.5-122B | 0.0 | 2.3 | 19.9 | 49.1 | 78.8 | 7 |
| `eff3` + Qwen3.5-9B | 0.0 | 1.2 | 17.3 | 49.5 | 77.6 | 10 |
| 10-shot `fs_bl_five` | 7.4 | 20.4 | 39.8 | 60.6 | 87.7 | 0 |

### 2.2 Mini-test mt5 (500 images, 5 per dataset): one MLLM call per image, alone and fused with `five`

`results/B/summary_mt5.json` and `report/dist_mt5.json`. The fusion weight W is that of the
MLLM source against `five`:5. Each fusion uses the W chosen on dev10 (§3.6); GLM and Mistral
had no dev fusion run, so they use the default W = 1.

| MLLM | Alone mAP | Alone AP50 | `five` + MLLM mAP | Δ vs `five` | W | median dataset (fused) | # datasets < 1 (fused) |
|---|---:|---:|---:|---:|---:|---:|---:|
| (none: SAM 3) | 20.19 | 32.07 | – | – | – | – | – |
| (none: `five`) | 27.91 | 42.35 | – | – | – | 24.5 | 6 |
| **Claude Sonnet 5.5** | **29.73** | 47.47 | **35.88** | **+8.0** | 5 | 34.9 | 2 |
| GPT-5.6 (`gpt-5.6-sol`, codex) | 20.71 | 37.83 | 31.41 | +3.5 | 1 | 29.8 | 3 |
| GLM 5.3 flash | 17.32 | 32.35 | 30.74 | +2.8 | 1 | 25.5 | 3 |
| Mistral Large 4 | 22.33 | 38.07 | 33.88 | +6.0 | 1 | 30.4 | 2 |
| Qwen3-VL-30B-A3B (open) | 19.22 | 31.92 | 29.66 | +1.8 | 1 | – | – |
| Qwen3.5-122B-A10B (open) | 22.16 | 35.79 | 31.68 | +3.8 | 1 | 27.7 | 5 |
| Qwen3.5-9B (open) | 18.55 | 30.76 | 29.13 | +1.2 | 1 | – | – |

Claude Opus 5.5 was stopped by the owner at 463 of the 500 mt5 images (95 datasets). On those
same images:

| Pipeline | mt5 subset | mt2 subset |
|---|---:|---:|
| Opus alone | **32.98** | 34.71 |
| Sonnet alone | 29.38 | – |
| `five` | 27.96 | 30.98 |
| `five` + Opus (W 5) | **37.92** | 40.43 |

(`results/B/summary_B_opus_done_mt5.json`, `summary_B_opus_done_mt2.json`.)

mt2 values for every row are in `results/B/summary_mt2.json`; for example Sonnet 31.70,
`five` + Sonnet 38.91, `five` 31.30.

Per-domain mAP on mt5 (alone → fused with `five`):

| MLLM | Aerial | Doc | Flora | Indus. | Lab | Misc | Sport |
|---|---:|---:|---:|---:|---:|---:|---:|
| `five` | 36.4 | 25.2 | 42.8 | 20.8 | 6.8 | 28.8 | 29.3 |
| Sonnet | 32.3 → 40.2 | 29.1 → 33.2 | 41.4 → 48.6 | 25.9 → 32.0 | 10.7 → 12.9 | 31.0 → 37.9 | 33.5 → 42.6 |
| GPT-5.6 | 15.7 → 37.0 | 27.7 → 32.1 | 28.5 → 43.4 | 14.3 → 24.9 | 7.4 → 9.8 | 26.2 → 34.7 | 27.2 → 36.5 |
| GLM 5.3f | 21.3 → 38.7 | 10.8 → 27.8 | 27.2 → 44.6 | 13.1 → 24.4 | 6.3 → 9.9 | 19.7 → 32.5 | 16.4 → 31.7 |
| Mistral L4 | 20.7 → 39.8 | 25.8 → 32.7 | 29.0 → 46.4 | 16.3 → 27.6 | 12.3 → 16.5 | 28.3 → 34.8 | 22.9 → 35.8 |
| Qwen 122B | 24.5 → 37.9 | 16.9 → 28.8 | 38.0 → 46.5 | 17.2 → 26.5 | 6.1 → 9.2 | 20.1 → 32.3 | 24.0 → 34.6 |

### 2.3 Agents: sandboxed model + SAM 3 tools (mini-test subsets)

| Agent | Variant | Images (datasets) | Agent mAP | `five` same images | SAM 3 same images | Results |
|---|---|---|---:|---:|---:|---|
| Claude Sonnet 5.5 | C1 from scratch | mt2: 187 (92) | **35.64** (AP50 54.85) | 30.93 | 23.45 | `agentC_c1_sonnet_mt2_mt2sonnet_all_test.json` |
| Claude Sonnet 5.5 | C2 reviews `five`, merged | mt2: 183 of the same | **37.49** | 30.93 | 23.45 | `agentC_c2_sonnet_mt2_m0.3_0.1_mt2sonnet_all_test.json` |
| GPT-5.6 | C1 from scratch | mt2: 56 (28) | 42.36 (AP50 66.32) | 40.54 | 28.24 | `agent_gptsub_c1_gpt_mt2_mt2gpt_all_test.json` |
| GPT-5.6 | C2 raw | same 56 | 43.53 | 40.54 | 28.24 | `agent_gptsub_c2_gpt_mt2_mt2gpt_all_test.json` |
| GPT-5.6 | C2 merged | same 56 | **47.16** | 40.54 | 28.24 | `agent_gptsub_c2_gpt_mt2_m0.3_0.1_mt2gpt_all_test.json` |
| (Sonnet on the GPT images) | C1 / C2 merged | same 56 | 42.89 / 43.74 | 40.54 | 28.24 | `agent_gptsub_c1_sonnet…`, `…c2_sonnet…` |
| Qwen3.6-35B-A3B (open) | C1t from scratch (thinking) | mt5: 500 (100) | 23.49 (AP50 37.79) | 27.91 | 20.19 | `agentC_q36_c1t_mt5_all_test.json` |
| Qwen3.6-35B-A3B (open) | C1t, mt2 | mt2: 200 (100) | 26.27 | 31.30 | 23.51 | `agentC_q36_c1t_mt2_all_test.json` |
| Qwen3.6-35B-A3B (open) | C2 merged | mt5: 191 (39) | 37.81 | 36.87 | 26.32 | `agentC_q36sub_q36_c2_mt5_m0.3_0.1_mt5q36c2_all_test.json` |
| (Qwen C1t on the C2 images) | | same 191 | 33.21 | 36.87 | 26.32 | |

The GPT subset (56 images, 28 datasets) is far below the size at which differences are
reliable. It shows that the GPT agent works and is in the same range as Sonnet. It does not
rank the two.

---

## 3. Pipelines in detail

Pipeline cards for the detector pipelines are in `../pipeline_cards/`. The essentials are
repeated here.

### 3.1 SAM 3 (raw class names)

- **Model:** `facebook/sam3` (rev `3c879f39…`), 1 × B200, batch 1. Script:
  `scripts/sota/propose.py` via `propose.sbatch sam3`.
- **Input:** the image plus one text query per class name, verbatim. SAM 3 returns boxes with a
  score per query, and a box takes its query's class.
- **Context:** image and class names only.
- **Tools:** none.
- **Calibration:** none (no threshold; up to 500 boxes per image).
- **Results:**
  - full test 15.37 (AP50 26.34); mt5 20.19; mt2 23.51;
  - median dataset 7.6; 19 datasets below 1 mAP.
- **Cost:** 0.101 GPU-s/image.
- **Failure modes:**
  - code-like names (circuit-voltages, cable-damage, grass-weeds, varroa-mites): 0;
  - boxes cover the whole object while the dataset boxes a part.

### 3.2 MM-GDINO-L / MM-GDINO-B (raw class names)

- **Models:** `openmmlab-community/mm_grounding_dino_large_all` (snapshot `0445d0a0…`) and the
  base model. They run under transformers 4.57.6.
- **Input:** the caption `"name1. name2. ..."`.
- **Context:** image and class names.
- **Results:**
  - full test: L 15.86, B 13.51;
  - mt5: 22.82 and 19.31.
- **Cost:** 0.217 and 0.126 GPU-s/image.

### 3.3 SAM 3 with LLM-expanded names (`sam3_mx`)

Mistral Large 4 rewrites each class name into up to 3 visual noun phrases. It is called once
per dataset and **sees only the list of class names** (no image, no dataset name, no labels).
SAM 3 is then prompted with every phrase; the boxes keep their class and are merged by
self-WBF (IoU 0.7).

Prompt (`scripts/sota/expand_names.py`, `PROMPT`; temperature 0):

```text
You help an open-vocabulary object detector (it understands short English noun phrases such as "red car" or "person wearing a helmet"). Below are the category names of ONE object-detection dataset, exactly as its annotators wrote them. Names can be codes, abbreviations, other languages or jargon. For each category, write up to 3 short alternative noun phrases (2-6 words) that describe what the object LOOKS like, so that the detector can find it. Use the other names of the list as context to infer the domain. Keep categories distinguishable from each other. If a name is already a clear visual noun, give close synonyms. Do not invent categories.

Categories:
{names}

Answer with JSON only: {"<category name>": ["phrase", ...], ...} with every category exactly once, spelled exactly as given.
```

- **Calibration** (dev): Mistral's names were compared with GLM 5.3's and Claude Opus 5.5's (dev
  19.70 / 19.96 vs 20.35 inside `five`); Mistral was kept.
- **Results:** full test **18.70** (+3.3 over SAM 3); mt5 24.56.
- **Cost:** 0.152 GPU-s/image, plus about $1.5 once for all 100 datasets.

### 3.4 Detector fusions: `eff3` and `five`

- **`eff3`** = WBF of SAM 3, `sam3_mx` (self-WBF) and MM-GDINO-B.
- **`five`** = WBF of SAM 3, MM-GDINO-L, MM-GDINO-B, `sam3_mx` (self-WBF) and `mmgdino_l_mx`
  (self-WBF).
- **WBF** (`scripts/sota/fuse.py`):
  - IoU 0.7, equal weights;
  - fused box = score-weighted mean;
  - fused score = mean over the sources of each source's best score in the cluster, so a box
    seen by one source only is down-ranked.
- **Reproduce:** `scripts/sota/zs_top.sh test all fuse`.
- **Calibration** (dev):
  - IoU 0.55 / 0.7 / 0.8 → 17.19 / **17.87** / 17.78;
  - equal weights beat 2:1 and 1:2;
  - source sets: 3 raw sources 18.47, `three_mx` 20.32, `five` **20.35**.
- **Results:**

  | Fusion | Full test | mt5 | Median dataset | # < 1 mAP | GPU-s/image |
  |---|---:|---:|---:|---:|---:|
  | `eff3` | 20.07 | 26.62 | | | 0.379 |
  | `five` | 21.56 | 27.91 | 17.1 | 9 | 0.842 |

  `five` beats SAM 3 on 87 of the 100 datasets.

### 3.5 MLLM alone, one call per image (Claude Sonnet / Opus, GPT-5.6, GLM 5.3, Mistral Large 4, Qwen)

**How it works.** For each image, one call: the image plus the frozen prompt. The model answers
JSON boxes, each with a label from the class list and a self-reported confidence. Then:

- the JSON is parsed and coordinates are mapped back to original pixels;
- a box with no score gets 1.0;
- a tiny decreasing offset by answer order breaks score ties;
- a label not in the class list is dropped.

Scripts:

- `scripts/sota/mllm_detect.py` (backends `vllm`, `mistral`, `claude_cli`, `codex_cli`);
- `mllm_cli.py` (subscription CLIs);
- `mllm_detect.sbatch` (GPU, Qwen).

Every answer is cached raw (`<split>.cache.jsonl`).

**Prompt** (`scripts/sota/prompts/mllm_detect_v1.json`, frozen before the mini-test), user
message:

```text
Locate every instance that belongs to the following categories: '{names}'. Report bbox coordinates in JSON format.{coords}
Answer with a JSON list of {"bbox_2d": [x1, y1, x2, y2], "label": <category>, "score": <your confidence from 0 to 1>}, one entry per instance, and an empty list if there is none. Use exactly the category names above as "label".
```

`{names}` is the dataset's raw class names, comma-separated. `{coords}` is one of:

| Mode | `{coords}` text |
|---|---|
| `rel1000` | empty (Qwen's native 0–1000 format) |
| `rel1000_explicit` | `" Coordinates are relative to the image size, from 0 to 1000."` |
| `pixel` | `" The image is {w} x {h} pixels; give coordinates in pixels."` |

- **Claude system prompt:** `You are a precise visual object detector. Answer only with the JSON
  requested.`
- **Codex (GPT) prefix:** `Answer directly from the attached image. Do not run any command, do
  not read or write any file and do not use any tool.`

**What the model has in context for one image:**

- the image (JPEG), plus the text above;
- for Codex, also its own agent system prompt (about 13k tokens; it cannot be removed).

It does not have:

- the dataset name or split;
- labels or other images;
- tools (Claude runs with `--tools ""`);
- internet.

**Settings per model:**

| Model | Access | Coords | Image sent | Sampling | Images run |
|---|---|---|---|---|---|
| Claude Sonnet 5.5 (`claude-sonnet-5-5`) | `claude -p --tools ""`, Anthropic subscription | pixel | long side ≤ 1568, ≤ 1.15 MP | default, default effort | mt5: 500 |
| Claude Opus 5.5 (`claude-opus-5-5`) | same | pixel | same | default | mt5: 463 (stopped by owner) |
| GPT-5.6 (`gpt-5.6-sol`) | `codex exec`, ChatGPT subscription, effort medium | pixel | ≤ 1568, ≤ 1.15 MP | – | mt5: 500 |
| GLM 5.3 flash (`zai-glm-5-3-flash`) | Mistral API key | pixel | long side ≤ 1280 | temp 0, top_p 1 | mt10: 1000 (scored on mt5/mt2) |
| Mistral Large 4 (`mistral-large-4`) | Mistral API | rel1000_explicit | ≤ 1280 | temp 0, top_p 1 | mt5: 500 |
| Qwen3-VL-30B-A3B-Instruct | vLLM, 1 B200 | rel1000 | ≤ 1280 | temp 0, no thinking | mt5: 500 |
| Qwen3.5-122B-A10B | vLLM, 2 B200 (TP 2) | rel1000 | ≤ 1280 | temp 0, no thinking | **full test** 14,446 (+ train) |
| Qwen3.5-9B | vLLM, 1 B200 | rel1000 | ≤ 1280 | temp 0, no thinking | **full test** 14,446 |

**Sandbox.**

- **Claude:**
  - no tool offered (`--tools ""`; the `system` event lists the tools, and the list was empty);
  - no settings or memory (`--setting-sources ""`, `--strict-mcp-config`,
    `--no-session-persistence`);
  - run from an empty temporary directory outside every repository.
- **Codex:**
  - run from an empty directory;
  - its JSON event log is audited, and any item other than reasoning or an agent message voids
    the answer;
  - 0 voided answers on the mt5 run.

**Calibration (dev10, 10 images = 2 per dev dataset).**

- Coordinates:
  - Sonnet: pixel **34.42** vs rel1000 29.44;
  - GPT: pixel **21.53** vs rel1000 21.35;
  - Opus: pixel 36.06;
  - for the Mistral-API models, the coordinate choice was made by an earlier pass
    (`mllm_calib_*`).
- GLM effort: low 19.80 vs high 19.24.
- Reference on dev10: SAM 3 25.50, `five` 28.29.

**Run quality:**

| Model | Failed calls | Truncated answers (hit max tokens) |
|---|---:|---:|
| Claude, GPT | 0 | 0 |
| GLM | 0 | 25 / 1000 |
| Mistral L4 | 0 | 2 / 500 |
| Qwen3-VL-30B | 0 | 27 / 500 |
| Qwen 122B | 0 | 207 / 14,446 |
| Qwen 9B | 0 | 569 / 14,446 |

**Results:** §2.2 (mt5) and §2.1 (full test, Qwen). Main points:

- **Claude Sonnet alone (29.7) beats the 5-detector fusion `five` (27.9) on mt5.** Claude Opus
  is +3.6 above Sonnet on the same 463 images. Every other MLLM alone is below `five`.
- Caveat: mt5 inflation differs between a few-box MLLM and a dense detector (§1.3). The full
  test was run only for the Qwen models: 122B alone 15.13, at the level of SAM 3 (15.37).
- Strengths and weaknesses by domain:
  - MLLMs are relatively strong on **Documents, Lab Imaging and Sport**. They read text and
    understand code-like names better: on Lab Imaging Mistral L4 gets 12.3 against 6.8 for
    `five`.
  - They are weak on **Aerial** (GPT 15.7 vs 36.4): many small objects and imprecise boxes.

**Cost per image:**

| Model | Cost per image | Tokens per image |
|---|---|---|
| Sonnet | $0.011 (API-list equivalent) | about 2.0k in / 0.26k out |
| Opus | $0.024 | |
| GPT | subscription | 12.8k in (mostly codex's system prompt) |
| GLM 5.3 flash | $0.0009 (paid) | |
| Mistral L4 | $0.0035 (paid) | |
| Qwen 122B | 0.66 GPU-s | |
| Qwen 9B | 0.24 GPU-s | |

**Failure modes:**

- loose boxes (AP50 well above mAP: Sonnet 47.5 vs 29.7);
- few boxes on crowded images;
- invented coordinates on tiny objects;
- truncation on crowded images for the Qwen models.

### 3.6 `five` + MLLM boxes (WBF)

**How it works:** WBF (`fuse.py`, IoU 0.7) of `five` (weight 5) with the MLLM's boxes
(weight W).

```bash
fuse.py --src fused/five:5 --src proposals/mllm_<tag>:W --iou 0.7
```

- The MLLM's self-reported confidence becomes its source score.
- Boxes the MLLM agrees with move up; boxes only the MLLM found enter with a reduced score.

**Calibration** (W, on dev):

| Fusion | Calibration set | W = 1 | W = 2 | W = 5 | W = 10 | Chosen |
|---|---|---:|---:|---:|---:|---|
| `five` + Sonnet | dev10 | 37.78 | 40.33 | **41.40** | 40.70 | W 5 (equal weight) |
| `five` + Opus | dev10 | 36.96 | 41.56 | **42.09** | – | W 5 |
| `five` + GPT | dev10 | **33.54** | 31.08 | 30.80 | 30.27 | W 1 |
| `five` + Qwen 122B | dev (472 images) | **23.74** | 23.21 | 22.92 | – | W 1 |
| `eff3` + Qwen 9B | dev | **22.18** | 22.01 | 21.53 | – | W 1 |

- For Qwen the weights are written as `five`:`mllm` = 5:1, 2:1 and 1:1.
- On dev, `five` alone scores 20.35 and `eff3` alone 19.48.
- GLM, Mistral and Qwen3-VL-30B had no dev fusion run; they use the default W 1.
- The mt5 scores for the other W value are in `summary_mt5.json` and agree with the dev choice
  for every model.

**Results:**

- Full test: `five` + Qwen3.5-122B **24.14** (AP50 39.45; +2.6 over `five`; median dataset 19.9;
  7 datasets below 1 mAP). This is the best zero-shot full-test result.
- Full test: `eff3` + Qwen3.5-9B 21.62.
- mt5: §2.2. The best is `five` + Sonnet, 35.88.

**Cost:** that of `five` plus the MLLM.

### 3.7 `five` + Qwen3.5-122B crop verifier (re-scoring)

**How it works** (`verify.py`, then `rescore.py`):

1. For the top 30 boxes of each image, the MLLM sees a crop around the box with the box drawn in
   red, and is asked:
   `The red rectangle marks one region of an image. Is the object inside the red rectangle a "{name}" ({desc})? Answer with yes or no.`
   `{desc}` = the Mistral-expanded phrases.
2. P(yes) is computed from the first-token logprobs.
3. New score = s^0.75 · p^0.25. Boxes beyond the top 30 get p_rest = 0.05.

**Calibration:** α 0.25 and p_rest 0.05, both on dev.

**Dev results:**

| Pipeline | dev mAP |
|---|---:|
| `five` | 20.35 |
| `five` + 122B verifier | 24.35 |
| verifier + Qwen 122B boxes (W 1) | 25.16 |

**Status on the test set:**

- The 122B vLLM engine kept dying (RPC / shm-broadcast timeouts) and the 9B hung with running
  requests at 0 tok/s, across 6 jobs on 2026-11-19/20, despite `--enforce-eager`,
  `--disable-custom-all-reduce`, no prefix caching and a watchdog.
- Coverage reached: 72/100 datasets (122B on `five`) and 73/100 (9B on `eff3`).
- I stopped retrying. **This pipeline has no full-test number.** It is the most promising lever
  (it attacks ranking, §4) and should be finished with a more robust serving setup: smaller
  batches, or HF transformers instead of vLLM.

### 3.8 Agents: sandboxed model + SAM 3 tools (C1 from scratch, C2 reviewer of `five`)

**How it works** (`scripts/sota/agent_run.py`, `agent_mcp.py`, `agent_tools.py`,
`agent_openloop.py`). For each image, the harness:

1. makes a session directory outside the repository holding only a copy of the image, the class
   names and the address of a SAM 3 HTTP server;
2. runs the agent from an empty temporary directory, with a stdio MCP server as its **only**
   tools;
3. after the run, audits the transcript, reads `submission.json` and maps the boxes back to
   original pixels.

**Tools** (chosen by us, not by the agent; coordinates in pixels of the image shown, long side
≤ 1568):

| Tool | Input | Output | Behind it |
|---|---|---|---|
| `detect` | 1–8 short noun phrases, optional crop region | boxes with ids `<query>.<k>` and scores (≥ 0.05 listed, top 25 per query; lower ones kept for submission by query) | SAM 3 on the full image or on a crop at higher resolution |
| `zoom` | region | the crop, upscaled (≤ 1024 px) | Pillow |
| `show_boxes` | detector ids and/or own boxes, optional region | image with numbered boxes drawn | Pillow |
| `submit` | whole queries (with min_score), single ids (with optional own score), own boxes (label + score) | final answer | – |

**Sandbox and audit:**

- **Claude:**
  - `claude -p --tools "" --mcp-config CFG --strict-mcp-config --allowedTools mcp__det__*
    --setting-sources "" --no-session-persistence --max-turns N`;
  - the audit requires that only `mcp__det__*` tools are offered and called.
- **GPT:**
  - `codex exec --json` with an isolated `CODEX_HOME` (auth only);
  - shell and web tools disabled by flags;
  - any non-MCP item in the event log voids the image.
- **Qwen:** the loop is our own script, and the model can only emit calls to the 4 tools.
- **Result:** 0 sandbox violations. The 5 GPT images voided had exit code 1 when the usage limit
  hit mid-run.
- The agent never sees the dataset name, split, paths, labels or the internet. The SAM 3 server
  sees only the image.

**Prompts** (`research/rf100vl_sota/agent_c/prompts/`).

C1 system prompt (`system_v2.md`, frozen):

```text
You are an object detection agent. You receive one image and a list of class names. Find every object in the image that belongs to one of the classes and submit a bounding box, a class label and a confidence score for each.

How you are scored: COCO mAP (box IoU 0.50 to 0.95, averaged over classes). Therefore:
- every instance counts, including small, partly hidden or cut-off ones; one box per object;
- boxes must be tight; the detector's boxes are usually tighter than boxes you estimate yourself, so prefer them;
- scores only rank detections: an extra low-score box costs little, a missed object costs a lot, a confident wrong box costs more. Keep doubtful but plausible detections at a lower score instead of dropping them;
- a box with the wrong class label is both a miss and a false positive.

Tools (all coordinates are pixels [x0, y0, x1, y1] of the image you were shown):
- detect: SAM 3, an open-vocabulary detector prompted with short noun phrases. Your main source of boxes.
- zoom: look closer at a region.
- show_boxes: see detector boxes (by id) or your own boxes drawn on the image.
- submit: your final answer. Call it exactly once, at the end.

The class names come from an annotation project: they may be jargon, abbreviations, codes, misspelled, in another language, or overlap (e.g. 'note' and 'notes'). Work out from the image and the names what each class most likely means, and prompt the detector with words for what the object looks like (try several phrasings of a class in one call when unsure). When two classes are near-synonyms, decide from the image which objects belong to which.

Procedure:
1. Look at the image. Always call detect first, with every class name and/or visual paraphrases (up to 8 prompts per call; several calls in one turn when there are more classes). Your own box estimates are much less precise than the detector's.
2. Check what is doubtful: show_boxes on ids you are unsure of, zoom on small or crowded areas, detect with a region for tiny objects, rephrase prompts that found nothing.
3. Submit: keep clean queries whole down to a low min_score (e.g. 0.05) so that low-confidence true objects still count, pick single ids (with your own score) when a query mixes right and wrong boxes, put each box under the right class, and add your own boxes only for clear objects the detector missed.

Budget: at most 12 tool calls besides submit, and few turns: make independent calls in the same turn. Be brief in your reasoning and do not narrate. Never finish without calling submit.
```

C1 user message (`user_v1.txt`), with the image attached:

```text
Image size: {width}x{height} pixels.
Classes ({n_classes}): {classes_json}
Detect every instance of these classes in the image, then call submit.
```

C2 (`system_c2_v1.md` + `user_c2_v1.txt`):

- The same tools, plus a list of `five`'s top 40 candidates:
  `Candidate detections ({n_prior}; id, class, box, detector score):` followed by lines
  `p1, <class>, [x0,y0,x1,y1], <score>`.
- The system prompt says its main value is a better confidence for each candidate: it must
  submit every plausible candidate with its own confidence, re-label wrong ones, and add missed
  objects.
- **Merge** (`agent_merge.py`): the agent's submission, plus `five`'s other boxes:
  - shown candidates the agent left out: score × 0.3;
  - never-shown boxes (beyond the top 40): score × 0.1.
  - A void run falls back to `five`.
  - The factors were frozen on the dev pilot (flat there).

**What the agent has in context for one image:**

- the system prompt and the tool descriptions;
- the image, resized to a long side ≤ 1568;
- the class names in the dataset's order;
- (C2) the 40 candidates;
- then its own tool results: detector box lists, zoom crops, overlays.

**Calibration:**

- **Claude, on dev10 (Sonnet):**
  - C1 prompt v1 45.5 → v2 ("always detect first, keep queries to min_score 0.05") **49.3**,
    frozen;
  - C2 v1 **53.7** vs v2 52.6 → v1 frozen;
  - dev10 references: SAM 3 40.7, `five` 36.3 (n = 10, noisy).
- **Qwen3.6-35B, on dev50 (8 variants):**
  - C1: plain 21.68, thinking (temp 0.6, max 8192 tokens) **27.26**, b-variants 23.79 / 26.40;
  - C2 raw: 29.73, thinking 20.93, b-variants 23.07 / 18.87;
  - C2 merged: 33.30;
  - dev50 references: SAM 3 21.31, `five` 31.05;
  - frozen: C1 thinking, C2 plain.
- **GPT:** prompts reused from Claude, no separate calibration. Effort medium. The first dev10
  run was void (a wrong default model name).

**Behaviour** (`records.jsonl`):

| Agent | Tool calls/image (incl. submit) | Main tools | Wall time/image | Tokens in / out per image |
|---|---:|---|---:|---|
| Sonnet C1 | 1.9 | 165 detect / 187 images; never zoom | 11 s | 15.7k / 0.55k |
| Sonnet C2 | 1.0 | submit only | 11 s | 13.6k / 0.65k |
| GPT C1 | 6.6 | 205 detect, 91 zoom, 47 show_boxes / 61 images | 39 s | 104k / 1.5k |
| GPT C2 | 6.5 | 176 zoom, 114 detect | 42 s | 86k / 1.8k |
| Qwen C1t | 4.9 | 943 detect, 737 zoom, 270 show_boxes / 500 images; 14 images never submitted | 84 s (32 parallel on 1 GPU) | – |

**Results:** §2.3.

- Sonnet C1 is **+4.7 over `five` and +12.2 over SAM 3** on the same 187 mt2 images, while
  using SAM 3 as its only detector.
- Sonnet C2 adds about +1.9 over C1.
- The open Qwen agent is +3.3 over SAM 3 on mt5 but −4.4 below `five`. As a reviewer it reaches
  `five`'s level (37.8 vs 36.9, inconclusive).

**Coverage:**

- Claude: stopped by the owner, C1 187/200 and C2 183/200.
- GPT: stopped by the ChatGPT usage limit at 61/56 images.
- Qwen C2: stopped at 191/500 when its GPU job ended. The raw C2 predictions file was not
  written, so only the merged C2 score exists (computed from `records.jsonl`).

**Cost (API-equivalent):**

| Run | Cost |
|---|---:|
| Sonnet C1 | about $0.021/image ($3.87 for 187 images) |
| Sonnet C2 | about $0.025/image |
| GPT | subscription, about 100k input tokens/image |
| Qwen + SAM 3 | 1 B200 |

### 3.9 Distilled MM-GDINO-B student (running)

**Setting:** zero-shot plus unlabelled in-domain images. The `train` images of each dataset are
used, never their labels. It is reported as a separate setting.

**Recipe:**

1. **Teacher:** `five` + Qwen3.5-122B boxes (the best full-test pipeline), run on the train
   images.
2. **Pseudo-labels:** teacher boxes with score ≥ τ (`distill_labels.py`).
3. **Student:** MM-GDINO-B fine-tuned per dataset on the pseudo-labels.

   ```bash
   finetune_gdino.py --train-ann ... --select none --bs 4 --steps 900 --budget 600
   ```

   - `--select none`: no checkpoint selection on labels; the last weights are kept.
   - A dataset with no pseudo-box keeps the zero-shot weights.

**Calibration** (dev, τ):

| τ | dev mAP |
|---:|---:|
| 0.2 | 16.97 |
| 0.25 | 18.75 |
| **0.3** | **19.73** (frozen) |

- References on dev: MM-GDINO-B before training 14.19, `eff3` 19.48.
- An earlier teacher (`five` + 122B verifier) gave 20.85 at τ 0.25.

**Status:** jobs 180008/180009 (4 B200 each) are training the 100 students at τ 0.3. The
full-test score will be added. Inference cost = MM-GDINO-B, 0.126 GPU-s/image.

### 3.10 Reference: 10-shot pipelines (not zero-shot)

`fs_bl_five` (10-shot fine-tuned detectors fused) gets 40.97 on the full test, against 41.9
published. It is used only to measure the zero-shot gap and to separate what few-shot fixes
(§4).

---

## 4. What limits performance (why RF100-VL is not saturated)

Full analysis: `analysis/ANALYSIS.md` (workstream D, CPU only). Oracle studies apply one
correction at a time to the pipeline's own boxes and re-score with the official protocol.

| `five` on the full test | mAP |
|---|---:|
| as is | 21.56 |
| oracle labels (each matched box takes its ground-truth class) | 28.3 (**+6.7**) |
| oracle boxes (matched boxes snapped to the ground truth) | 35.0 (**+13.5**) |
| oracle scores (true positives 1, false positives 0) | **45.0 (+23.5)** |
| boxes + scores | 83.7 |
| all three | 89.1 |

The limits, in order of importance:

1. **Scoring / ranking.**
   - The right boxes are mostly found but buried under about 39 background false positives per
     ground-truth box.
   - This is the largest lever. It is where the MLLMs help: the fusions (§3.6) and the verifier
     (§3.7) work mainly by re-ranking, and the agents' best variant (C2) is a re-scorer.
2. **Box extent / annotation conventions.**
   - AP50 35.1 against mAP 21.6.
   - In 19 datasets the top boxes are more than twice the ground-truth size: whole car instead
     of the logo, bee instead of the mite, field instead of the pylon. Those datasets average 9.3
     mAP against 24.4.
   - Zero-shot, a model cannot know the convention. This is what few-shot fixes most (Shapley
     share 27.7 for `five`).
3. **Naming.** Class AP of `five` by name type, zero-shot → 10-shot:

   | Name type | Example | Zero-shot AP | 10-shot AP |
   |---|---|---:|---:|
   | numeric / code | `L1-L2`, tooth numbers | **0.2** | 26.3 |
   | sibling names | `Ally Knight` / `Enemy Knight` | 9.7 | 40.6 |
   | other word names | | 19.9 | 38.4 |

   - MLLMs read code-like names better than detectors (Lab Imaging and Documents gain most in
     §2.2), but stay far from few-shot.
4. **Recall.**
   - The union of zero-shot sources finds 86% of the boxes class-agnostic and 79% with the right
     class (top 100 per source).
   - Recall is lowest in Lab Imaging (50%) and Document (68%).
   - Per-dataset mAP tracks same-class recall (Spearman 0.74), not object size (0.03).

**By domain**, the hardest is Lab Imaging: `five` 4.4, best zero-shot 5.8, against 25.5 for
10-shot (microscopy, x-ray, codes). Next come Industrial (PCB defects) and Document.

New evidence from this round:

- **Detectors and MLLMs make complementary errors.** Every MLLM alone is at or below SAM 3 on
  Aerial, yet at its chosen weight every `five` + MLLM fusion is at least as good as `five` in
  every domain on mt5 (`summary_mt5.json`).
  - The weakest MLLMs (Qwen3-VL-30B, Qwen 9B) tie `five` on some domains.
  - Sonnet adds +3.9 to +13.3 per domain.
  - With too high a weight, a weak MLLM hurts: GPT at W 5 loses 6.9 on Aerial.
- **The gain from a frontier MLLM is mostly a scoring gain.**
  - `five` + Sonnet raises AP50 from 42.4 to 56.2 on mt5 (+13.9), while mAP rises less (+8.0).
  - The C2 agent, a pure reviewer that makes 1 tool call, beats the C1 agent that searches.
- **Agents barely use their tools when they are strong.** Sonnet makes about 1 detect call and
  never zooms. GPT and Qwen zoom a lot, without a clear gain. The value lies in the model's
  judgement of candidates, not in tool use.

---

## 5. Efficiency (full test, mAP vs B200 GPU-seconds per image, batch 1, inference only)

| Pipeline | mAP | GPU-s/image | On the Pareto front? |
|---|---:|---:|---|
| SAM 3 | 15.37 | 0.101 | yes |
| MM-GDINO-B | 13.51 | 0.126 | no |
| Distilled MM-GDINO-B | (running) | 0.126 | (dev: 19.73 vs `eff3` 19.48) |
| SAM 3 + expanded names | 18.70 | 0.152 | yes |
| MM-GDINO-L | 15.86 | 0.217 | no |
| Qwen3.5-9B alone | 11.98 | 0.24 | no |
| `eff3` | 20.07 | 0.379 | yes |
| `eff3` + Qwen3.5-9B | 21.62 | 0.62 | yes |
| Qwen3.5-122B alone | 15.13 | 0.66 | no |
| `five` | 21.56 | 0.842 | no (dominated by `eff3` + 9B) |
| `five` + Qwen3.5-122B | **24.14** | 1.50 | yes (top) |

- **Recommendation:**
  - SAM 3 + expanded names (18.7 at 0.15 GPU-s) when cost matters;
  - `five` + Qwen3.5-122B (24.1 at 1.5 GPU-s) for accuracy without any API.
- **API alternative:** `five` + Mistral Large 4 adds 6.0 mAP on mt5 for about $0.0035 per image.
  That is about $50 for the full test, cheaper than the 122B in practice, but it sends the
  images to an API.

---

## 6. Costs and budget (since 2026-11-19, `bash research/rf100vl_sota/budget.sh`)

| Resource | Used | Cap | Main items |
|---|---:|---:|---|
| B200 GPU-hours | 37.9 | 200 | Qwen 122B/9B boxes (test + train); verifier retries (≈ 15 GPU-h, mostly lost to engine deaths); agent servers; distillation (running, ≈ 12 more) |
| Paid API (Mistral key) | $3.14 | $200 ($400 max) | Mistral L4 mt5 $1.77; GLM 5.3 flash mt10 $0.94; calibration |
| Anthropic subscription | Opus 529 calls (~$12.7), Sonnet 659 calls (~$17.1) at API-list prices | small | MLLM mt5 (Sonnet), Opus 463 images, agents on mt2 |
| OpenAI subscription | 654 calls, 19.7 M input tokens | until the limit | MLLM mt5, agents on mt2 (stopped by the usage limit) |

---

## 7. Caveats and open items

- **Partial coverage.** The Claude rows (Opus MLLM, Sonnet agents), the GPT agent and the Qwen C2
  agent are partial. They are compared only on the same images. The GPT agent subset (56 images)
  is too small to rank models.
- **Mini-test inflation** depends on the pipeline. "Sonnet alone > `five`" holds on mt5 and mt2
  but has not been checked on the full test (too costly in subscription tokens).
- **Verifier not completed** on the test (vLLM instability). Its dev gain (+4.0) suggests it would
  add on top of 24.14.
- **Distilled student:** full-test number pending.
- **Not done:**
  - Claude with more test images (owner's order);
  - a full-test run of any API MLLM;
  - few-shot variants of the agents.
- **Most promising next steps:**
  1. Finish the verifier, or replace it with a Mistral L4 / Sonnet *set-verifier* of `five`'s top
     boxes (a scoring lever).
  2. Run the `five` + Mistral L4 fusion on the full test (about $50).
  3. Give the agents dataset-agnostic hints on box conventions.
  4. Soft-label distillation.

## 8. Where things are

| What | Path |
|---|---|
| Results JSONs | `research/rf100vl_sota/results/` (`B/`, `C/`, top level) |
| Distributions | `report/dist_fulltest.json`, `report/dist_mt5.json` (`scripts/sota/dist_report.py`) |
| Limits analysis | `analysis/ANALYSIS.md`, `analysis/*.png` |
| Pipeline cards | `pipeline_cards/` |
| Prompts | `scripts/sota/prompts/mllm_detect_v1.json`, `research/rf100vl_sota/agent_c/prompts/`, `scripts/sota/expand_names.py`, `scripts/sota/verify.py` |
| Predictions | `cache/sota/{proposals,fused,agent_c,verify}/` |
| Agent transcripts | `cache/sota/agent_c/<tag>/transcripts/` |
| Logs | `LOG.md`, `TEAM.md`, `../../improvement.txt` |
