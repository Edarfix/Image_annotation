# MLLM alone: one call per image

Models: Claude Sonnet 5.5, Claude Opus 5.5, GPT-5.6, GLM 5.3 flash, Mistral Large 4, and the open
Qwen3-VL-30B-A3B, Qwen3.5-122B-A10B and Qwen3.5-9B.

Notebook with images: [`../notebooks/02_mllm_alone.ipynb`](../notebooks/02_mllm_alone.ipynb).
Source: `report/REPORT_FULL.md` §3.5, `analysis/failures/FAILURES.md`.

## 1. How it works

For each image there is one call: the image plus the frozen prompt below. The model answers a JSON
list of boxes, each with a label from the class list and a self-reported confidence. Then:

1. The JSON is parsed and the coordinates are mapped back to original pixels.
2. A box with no score gets 1.0.
3. A tiny decreasing offset, by answer order, breaks score ties.
4. **A label not in the class list is dropped.**

Scripts:

- `scripts/sota/mllm_detect.py` (backends `vllm`, `mistral`, `claude_cli`, `codex_cli`);
- `mllm_cli.py` (subscription CLIs);
- `mllm_detect.sbatch` (GPU, Qwen).

Every raw answer is cached (`cache/sota/proposals/mllm_<tag>/<dataset>/<split>.raw.jsonl` and
`.cache.jsonl`).

## 2. Prompt (verbatim)

File: `scripts/sota/prompts/mllm_detect_v1.json`, frozen before the mini-test.

User message:

```text
Locate every instance that belongs to the following categories: '{names}'. Report bbox coordinates in JSON format.{coords}
Answer with a JSON list of {"bbox_2d": [x1, y1, x2, y2], "label": <category>, "score": <your confidence from 0 to 1>}, one entry per instance, and an empty list if there is none. Use exactly the category names above as "label".
```

- `{names}` = the dataset's raw class names, joined by `", "`, inside **one quoted string**. This
  causes the prompt bug in §8.
- `{coords}` is one of:

| Mode | `{coords}` text |
|---|---|
| `rel1000` | empty (Qwen's native 0–1000 format) |
| `rel1000_explicit` | ` Coordinates are relative to the image size, from 0 to 1000.` |
| `pixel` | ` The image is {w} x {h} pixels; give coordinates in pixels.` |

- Claude system prompt: `You are a precise visual object detector. Answer only with the JSON
  requested.`
- Codex (GPT) prefix: `Answer directly from the attached image. Do not run any command, do not
  read or write any file and do not use any tool.` followed by a blank line.

## 2b. Round 2 (workstream B, 2026-11-21): prompt v2, effort low, lenient parse

Prompt v2 (`scripts/sota/prompts/mllm_detect_v2.json`, `names_format: json`). It is v1 with the names
sent as a JSON list (`json.dumps` of the raw names, e.g. `["peix", "taca"]`) and a stricter last
sentence. User message, verbatim:

```text
Locate every instance that belongs to the following categories: {names}. Report bbox coordinates in JSON format.{coords}
Answer with a JSON list of {"bbox_2d": [x1, y1, x2, y2], "label": <category>, "score": <your confidence from 0 to 1>}, one entry per instance, and an empty list if there is none. Use exactly one of the category names of this list as "label".
```

The `{coords}` texts, the Claude system prompt and the Codex prefix are unchanged.

Two other levers were kept:

- **`--effort low`** for Mistral L4 and GLM 5.3. Both are reasoning models on the API. With the
  default effort, Mistral L4 used about 545 reasoning tokens per image, and some answers came back
  empty at the token limit. Low effort gave +1.4 on dev for ML4, ran about 2× faster, and produced
  1 empty answer in 472 instead of 15 in 376.
- **`--lenient` parse** (`match_label`). It tries the exact label first, then singular/plural,
  then the unique class name contained in the label; an ambiguous label is dropped. Invalid-label
  boxes went from 1.6% to 0.3%.

Settings frozen on dev:

| Model | Coords | Max side | Other |
|---|---|---:|---|
| Mistral L4 | `rel1000_explicit` | 1280 | temp 0 |
| GLM 5.3 flash | pixel | 1280 | max_tokens 16384 |
| Sonnet | pixel | 1568 | |

Dropped (`../../ws/B.md`):

- 2×2 tiling of crowded images: ML4 alone 22.88 → 23.23 on mt5, for 2.1× the calls on those
  images;
- reading `box_2d` as [y, x, y, x]: xy 15.27 vs yx 0.45 on dev, so it is no bug;
- default effort for set-verification: empty answers.

## 3. Context per image

- **In context:** the image (JPEG) and the text above.
- **Codex only:** its own agent system prompt (about 13k tokens). It cannot be removed.
- **Not in context:** the dataset name or split, labels, other images, tools, internet.

## 4. Settings, tools and sandbox

| Model | Access | Coords | Image sent | Sampling | Images run |
|---|---|---|---|---|---|
| Claude Sonnet 5.5 (`claude-sonnet-5-5`) | `claude -p --tools ""`, Anthropic subscription | pixel | long side ≤ 1568, ≤ 1.15 MP | default, default effort | mt5: 500 |
| Claude Opus 5.5 (`claude-opus-5-5`) | same | pixel | same | default | mt5: 463 (stopped by owner) |
| GPT-5.6 (`gpt-5.6-sol`) | `codex exec`, ChatGPT subscription, effort medium | pixel | ≤ 1568, ≤ 1.15 MP | – | mt5: 500 |
| GLM 5.3 flash (`zai-glm-5-3-flash`) | Mistral API key | pixel | long side ≤ 1280 | temp 0, top_p 1 | mt10: 1000 (scored on mt5/mt2) |
| Mistral Large 4 (`mistral-large-4`) | Mistral API | rel1000_explicit | ≤ 1280 | temp 0, top_p 1 | mt5: 500 |
| Qwen3-VL-30B-A3B-Instruct | vLLM, 1 B200 | rel1000 | ≤ 1280 | temp 0, no thinking | mt5: 500 |
| Qwen3.5-122B-A10B | vLLM, 2 B200 (TP 2) | rel1000 | ≤ 1280 | temp 0, no thinking | full test 14,446 (+ train) |
| Qwen3.5-9B | vLLM, 1 B200 | rel1000 | ≤ 1280 | temp 0, no thinking | full test 14,446 |

**Claude sandbox:**

- no tool is offered (`--tools ""`; the `system` event lists the tools, and the list is empty);
- no settings or memory (`--setting-sources ""`, `--strict-mcp-config`,
  `--no-session-persistence`);
- runs from an empty temporary directory outside every repository.

**Codex sandbox:**

- runs from an empty directory;
- its JSON event log is audited, and any item other than reasoning or an agent message voids the
  answer;
- 0 answers were voided on mt5.

## 5. Calibration

Calibration used dev10: 2 valid images per dev dataset in REPORT_FULL. The results files are named
`B_dev10` and hold 10 per dataset (`lists/B_dev10_valid.json`).

| Model | Choice | Result |
|---|---|---|
| Sonnet | coordinate format | pixel **34.42** vs rel1000 29.44 |
| GPT | coordinate format | pixel **21.53** vs rel1000 21.35 |
| Opus | coordinate format | pixel 36.06 |
| GLM | effort | low 19.80 vs high 19.24 |
| Mistral-API models | coordinate format | chosen by an earlier pass (`mllm_calib_*`) |

Dev10 references: SAM 3 25.50, `five` 28.29.

**Run quality** (failed calls / answers truncated at the token limit):

| Model | Failed calls | Truncated answers |
|---|---:|---:|
| Claude, GPT | 0 | 0 |
| GLM | 0 | 25 / 1000 |
| Mistral L4 | 0 | 2 / 500 |
| Qwen3-VL-30B | 0 | 27 / 500 |
| Qwen 122B | 0 | 207 / 14,446 |
| Qwen 9B | 0 | 569 / 14,446 |

## 6. Evaluation data

- mt5 (500 images, 5 per dataset): every model. Opus was stopped at 463 images (95 datasets).
- mt2 values: `results/B/summary_mt2.json`.
- Full test: the Qwen models only. The subscription models are never run on the full test, by
  rule.

## 7. Results

### mt5 (500 images)

Results: `results/B/summary_mt5.json` and `B/B_<model>_mt5_all_test.json`.

| MLLM | mAP | AP50 | Aerial | Doc | Flora | Indus. | Lab | Misc | Sport | median ds | p10 | p90 | # ds < 1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SAM 3 (ref.) | 20.19 | 32.07 | 31.0 | 15.2 | 29.2 | 16.6 | 3.9 | 23.0 | 15.4 | 13.2 | 0.0 | 52.3 | 13 |
| `five` (ref.) | 27.91 | 42.35 | 36.4 | 25.2 | 42.8 | 20.8 | 6.8 | 28.8 | 29.3 | 24.5 | 2.4 | 60.0 | 6 |
| **Claude Sonnet 5.5** | **29.73** | 47.47 | 32.3 | 29.1 | 41.4 | 25.9 | 10.7 | 31.0 | 33.5 | 27.8 | 1.7 | 65.2 | 9 |
| GPT-5.6 | 20.71 | 37.83 | 15.7 | 27.7 | 28.5 | 14.3 | 7.4 | 26.2 | 27.2 | 17.0 | 0.7 | 44.6 | 13 |
| GLM 5.3 flash | 17.32 | 32.35 | 21.3 | 10.8 | 27.2 | 13.1 | 6.3 | 19.7 | 16.4 | 11.2 | 0.3 | 41.0 | 15 |
| Mistral Large 4 | 22.33 | 38.07 | 20.7 | 25.8 | 29.0 | 16.3 | 12.3 | 28.3 | 22.9 | 19.2 | 3.0 | 46.2 | 4 |
| Qwen3-VL-30B-A3B | 19.22 | 31.92 | 22.7 | 13.8 | 30.4 | 14.3 | 2.3 | 23.9 | 22.1 | 11.2 | 0.0 | 48.2 | 19 |
| Qwen3.5-122B-A10B | 22.16 | 35.79 | 24.5 | 16.9 | 38.0 | 17.2 | 6.1 | 20.1 | 24.0 | 15.0 | 0.1 | 57.1 | 15 |
| Qwen3.5-9B | 18.55 | 30.76 | 24.4 | 16.9 | 31.9 | 14.6 | 1.1 | 15.8 | 18.2 | 12.6 | 0.0 | 49.1 | 22 |

- The distribution columns come from `report/dist_mt5.json`.
- "# ds < 1" counts the datasets below 1 mAP (`n_zero` in that file).

### Round 2 (prompt v2, `--effort low`, `--lenient`)

| Pipeline | mt5 mAP | AP50 | v1 on mt5 | Full test | median ds (full) | # ds < 1 (full) | JSON |
|---|---:|---:|---:|---:|---:|---:|---|
| Claude Sonnet 5.5 v2 | **30.83** | 49.16 | 29.73 | – (subscription, not run) | | | `B/B2_sonnet_v2_mt5_all_test` |
| Mistral Large 4 v2 low | 22.88 | 39.34 | 22.33 | **16.48** (AP50 31.72) | 13.7 | 3 | `zs_mllm_ml4v2_all_test` |
| GLM 5.3 flash v2 low | 17.86 | 32.6 | 17.32 | 13.07 (AP50 26.21) | 9.9 | 10 | `zs_mllm_glmv2_all_test` |

- Mistral L4 v2 is the best MLLM alone on the full test: 16.48, against 15.13 for Qwen 122B and
  15.37 for SAM 3. It is the first API MLLM run on all 14,446 test images, at about $0.0045 per
  image (upper-bound list price). GLM v2 costs $0.0012 per image ($17.45 for the full test).
- v1 → v2 gains on mt5 are under the 2-mAP bar. On the bug datasets (Sonnet, mt5): peixos-fish
  0 → 27.3, orgharvest 0 → 10.8, train 0 → 3.8; stomata-cells goes 39.5 → 27.6 (5 images).
- Full-test distribution: `report/dist_docs_b2.json`.

### Claude Opus 5.5 on its 463 images

| Pipeline | mAP (463 mt5 images) | mAP (mt2 subset) | median ds | # ds < 1 |
|---|---:|---:|---:|---:|
| **Opus alone** | **32.98** | 34.71 | 29.4 | 6 |
| Sonnet alone | 29.38 | – | 26.6 | 9 |
| `five` | 27.96 | 30.98 | 24.5 | 6 |

Results: `results/B/summary_B_opus_done_mt5.json`, `summary_B_opus_done_mt2.json`; distribution in
`report/dist_docs.json`.

### Full test (Qwen only)

| Pipeline | mAP | AP50 | Aerial | Doc | Flora | Indus. | Lab | Misc | Sport | median | p10 | p90 | # ds < 1 | GPU-s/img |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SAM 3 (ref.) | 15.37 | 26.34 | 22.1 | 11.6 | 24.3 | 10.7 | 2.9 | 18.0 | 12.8 | 7.6 | 0.0 | 38.2 | 19 | 0.10 |
| Qwen3.5-122B alone | 15.13 | 27.37 | 14.3 | 11.3 | 27.5 | 11.0 | 3.4 | 16.8 | 12.0 | 10.9 | 0.4 | 36.1 | 14 | 0.66 |
| Qwen3.5-9B alone | 11.98 | 22.10 | 12.5 | 9.8 | 22.6 | 8.8 | 1.1 | 12.1 | 8.8 | 8.7 | 0.1 | 28.8 | 20 | 0.24 |

### Main points

- **Claude Sonnet alone (29.7) beats the 5-detector fusion `five` (27.9) on mt5.**
  - Opus is +3.6 above Sonnet on the same 463 images.
  - Every other MLLM alone is below `five`.
  - This has not been checked on the full test. The mt5 inflation differs between a few-box MLLM
    and a dense detector.
- **Strong domains:** MLLMs are relatively strong on Documents, Lab Imaging and Sport. They read
  text and understand code-like names better: on Lab Imaging, Mistral L4 gets 12.3 against 6.8
  for `five`.
- **Weak domain:** Aerial (GPT 15.7 vs `five` 36.4), because of many small objects and imprecise
  boxes.

## 8. Failure modes

Images are in notebooks 02 and 07.

1. **Loose boxes.**
   - AP50 is far above mAP (Sonnet 47.5 vs 29.7).
   - Recall drops by about 20 points from IoU 0.5 to IoU 0.75.
   - The boxes are estimated by eye. Sonnet loses most to `five` where it finds the object but
     boxes it loosely: football players (recall 94%, AP75 28.6 vs 87.6), signatures (AP50 76 vs
     94), wildfire smoke, grapes.
2. **Few boxes; dense images.**
   - Sonnet gives 5.8 boxes per image and misses about half the objects (same-class recall
     51.5%).
   - On the densest quarter of the datasets (about 21 objects per image) it ties `five` and misses
     57% of the ground truth.
   - The Qwen models also truncate on crowded images.
3. **Invented coordinates on tiny objects.**
4. **Prompt-format bug.**
   - The names are sent as one quoted string (`'peix, taca'`). On a few datasets the model returns
     that whole string as the label, and the parser then drops the box.
   - Datasets hit: orgharvest (all models), peixos-fish (Sonnet: 0 mAP), train, stomata-cells,
     canalstenosis, water-meter (Qwen3-VL).
   - Overall only 0.3–3.9% of answer boxes are lost this way, but whole datasets go to 0.
   - **Fixed in round 2** by prompt v2 (names as a JSON list) and the lenient parse (§2b). The
     notebook `03_five_plus_mllm.ipynb` §6 shows v1 against v2 on peixos-fish and orgharvest.
5. **Where MLLMs win:** box extent and naming. On mt5, Sonnet vs `five`:
   - electric pylons 30.9 vs 5.6;
   - water meter 34.1 vs 1.4;
   - stomata 39.5 vs 8.7;
   - mahjong 45.4 vs 5.0;
   - actions 46.1 vs 12.0.

**Ranking diagnosis** (FAILURES.md, mt5):

- A frontier MLLM ranks its few boxes well: an oracle score adds only +1.8 to Sonnet, against
  +22.1 to `five`.
- It has 0.17 background false positives per ground-truth box, against 109 for `five`.
- So detectors and MLLMs fail in opposite ways. This is why the fusion works
  ([`five_plus_mllm.md`](five_plus_mllm.md)).

## 9. Cost per image

| Model | Cost per image | Tokens per image |
|---|---|---|
| Sonnet | $0.011 (API-list equivalent) | about 2.0k in / 0.26k out |
| Opus | $0.024 | |
| GPT | subscription | 12.8k in (mostly codex's system prompt) |
| GLM 5.3 flash | $0.0009 (paid) | |
| Mistral L4 | $0.0035 (paid) | |
| Qwen 122B | 0.66 GPU-s | |
| Qwen 9B | 0.24 GPU-s | |

## 10. Status

Workstream B finished on 2026-11-21. Its results are in §2b and §7. Workstream A's box tightening
of MLLM boxes is still running; notes in `../../ws/A.md`.
