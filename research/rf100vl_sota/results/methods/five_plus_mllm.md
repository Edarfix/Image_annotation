# `five` + MLLM boxes (WBF fusion)

Notebook with images: [`../notebooks/03_five_plus_mllm.ipynb`](../notebooks/03_five_plus_mllm.ipynb).
Source: `report/REPORT_FULL.md` §3.6, §4; `analysis/failures/FAILURES.md`.

**The best zero-shot pipelines of the project:**

- full test: **`five` + Qwen3.5-122B + Mistral L4 v2 + GLM 5.3 v2 boxes (5:1:1:1), 27.35**
  (round 2, §5b). The images go to the Mistral API.
- full test, open models only: `five` + Qwen3.5-122B boxes, 24.14. No API, no labels.
- mt5: `five` + Claude Sonnet 5.5, 35.88. Round 2: `five` + Sonnet v2 + ML4 v2 (5:5:1), **37.24**.
  The +1.4 is under the 2-mAP bar.
- mt5, on its 463-image subset: `five` + Claude Opus 5.5, **37.92**.

## 1. How it works

WBF (`scripts/sota/fuse.py`, IoU 0.7) of two sources:

- the detector fusion [`five`](detectors_fusions.md), weight 5;
- the boxes of one [MLLM call per image](mllm_alone.md), weight W.

```bash
fuse.py --src fused/five:5 --src proposals/mllm_<tag>:W --iou 0.7
```

- The MLLM's self-reported confidence becomes its source score.
- Fused score = weighted mean over the sources of each source's best score in the cluster.
  - Boxes the MLLM agrees with move up.
  - Boxes only the MLLM found enter with a reduced score.
  - `five` boxes the MLLM did not confirm are diluted.

## 2. Prompts and context

- There is no new prompt: the MLLM boxes are those of the frozen `mllm_detect_v1` prompt
  ([`mllm_alone.md`](mllm_alone.md) §2). The `five` boxes come from its own pipeline.
- Per image, the MLLM sees only the image and the raw class names. It never sees `five`'s boxes.
  The fusion is pure post-processing, on CPU.
- No tools.

## 3. Calibration of W (dev)

| Fusion | Calibration set | W = 1 | W = 2 | W = 5 | W = 10 | Chosen |
|---|---|---:|---:|---:|---:|---|
| `five` + Sonnet | dev10 | 37.78 | 40.33 | **41.40** | 40.70 | W 5 (equal weight) |
| `five` + Opus | dev10 | 36.96 | 41.56 | **42.09** | – | W 5 |
| `five` + GPT | dev10 | **33.54** | 31.08 | 30.80 | 30.27 | W 1 |
| `five` + Qwen 122B | dev (472 images) | **23.74** | 23.21 | 22.92 | – | W 1 |
| `eff3` + Qwen 9B | dev | **22.18** | 22.01 | 21.53 | – | W 1 |

- For Qwen, the weights are written as `five`:`mllm` = 5:1, 2:1 and 1:1.
- Dev references: `five` alone 20.35, `eff3` alone 19.48, `five` on dev10 28.29.
- GLM, Mistral and Qwen3-VL-30B had no dev fusion run. They use the default W 1.
- The mt5 scores for the other W value (`results/B/summary_mt5.json`) agree with the dev choice for
  every model.

## 4. Evaluation data

| Fusion | Eval set |
|---|---|
| `five` + Qwen 122B, `eff3` + Qwen 9B | full test (Qwen ran on all 14,446 test images) |
| subscription and API models | mt5 (500 images) and mt2 |
| Opus | its 463-image mt5 subset |

## 5. Results

### Full test

| Pipeline | mAP | AP50 | Aerial | Doc | Flora | Indus. | Lab | Misc | Sport | median | p10 | p90 | # ds < 1 | GPU-s/img | JSON |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `five` | 21.56 | 35.05 | 27.9 | 18.5 | 35.1 | 14.9 | 4.4 | 22.5 | 21.8 | 17.1 | 1.2 | 49.6 | 9 | 0.84 | `zs_five_all_test` |
| `eff3` + Qwen3.5-9B | 21.62 | 36.05 | 28.0 | 20.0 | 34.5 | 15.5 | 4.0 | 23.0 | 20.2 | 17.3 | 1.2 | 49.5 | 10 | 0.62 | `zs_eff3_mllmq9_all_test` |
| **`five` + Qwen3.5-122B** | **24.14** | 39.45 | 29.3 | 22.0 | 38.4 | 18.2 | 5.8 | 25.1 | 22.9 | 19.9 | 2.3 | 49.1 | 7 | 1.50 | `zs_five_mllmq122_all_test` |
| *10-shot `fs_bl_five`* | *40.97* | 62.72 | 42.3 | 37.7 | 45.7 | 44.1 | 25.5 | 43.5 | 41.6 | 39.8 | 20.4 | 60.6 | 0 | – | `fs_bl_five_all_test` |

- `five` + Qwen3.5-122B is +2.6 over `five` and the best zero-shot full-test result. The best
  published zero-shot result is 15.7.
- `eff3` + Qwen 9B is on the Pareto front (21.6 at 0.62 GPU-s/image).

### mt5 (500 images), each fusion at its chosen W

| MLLM | Alone mAP | `five` + MLLM mAP | AP50 | Δ vs `five` | W | Aerial | Doc | Flora | Indus. | Lab | Misc | Sport | median ds | p10 | # ds < 1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| (`five` alone) | 27.91 | – | 42.35 | – | – | 36.4 | 25.2 | 42.8 | 20.8 | 6.8 | 28.8 | 29.3 | 24.5 | 2.4 | 6 |
| **Claude Sonnet 5.5** | 29.73 | **35.88** | 56.2 | **+8.0** | 5 | 40.2 | 33.2 | 48.6 | 32.0 | 12.9 | 37.9 | 42.6 | 34.9 | 5.3 | 2 |
| GPT-5.6 | 20.71 | 31.41 | 48.6 | +3.5 | 1 | 37.0 | 32.1 | 43.4 | 24.9 | 9.8 | 34.7 | 36.5 | 29.8 | 3.1 | 3 |
| GLM 5.3 flash | 17.32 | 30.74 | 47.8 | +2.8 | 1 | 38.7 | 27.8 | 44.6 | 24.4 | 9.9 | 32.5 | 31.7 | 25.5 | 3.6 | 3 |
| Mistral Large 4 | 22.33 | 33.88 | 52.6 | +6.0 | 1 | 39.8 | 32.7 | 46.4 | 27.6 | 16.5 | 34.8 | 35.8 | 30.4 | 7.7 | 2 |
| Qwen3-VL-30B-A3B | 19.22 | 29.66 | 45.3 | +1.8 | 1 | 38.4 | 26.8 | 42.8 | 24.7 | 6.8 | 30.5 | 33.9 | 23.7 | 3.6 | 6 |
| Qwen3.5-122B-A10B | 22.16 | 31.68 | 47.8 | +3.8 | 1 | 37.9 | 28.8 | 46.5 | 26.5 | 9.2 | 32.3 | 34.6 | 27.7 | 2.9 | 5 |
| Qwen3.5-9B | 18.55 | 29.13 | 44.2 | +1.2 | 1 | 37.1 | 27.4 | 43.5 | 23.1 | 6.7 | 30.0 | 30.7 | 24.8 | 2.2 | 6 |

Opus subset (463 mt5 images and its mt2 part, `summary_B_opus_done_mt5.json`, `_mt2.json`; in fusion, Opus is +2.4 over Sonnet on these images, just above the 2-mAP bar of mt5, and +1.6 on mt2, under its 3-mAP bar):

| Pipeline | mAP | mt2 subset | median ds | p10 | # ds < 1 |
|---|---:|---:|---:|---:|---:|
| `five` | 27.96 | 30.98 | 24.5 | 2.1 | 6 |
| `five` + Sonnet (W 5) | 35.55 | 38.82 | | | |
| **`five` + Opus (W 5)** | **37.92** | 40.43 | 36.1 | 6.5 | 2 |

Example mt2 values: `five` + Sonnet 38.91, `five` 31.30 (`summary_mt2.json`).

### 5b. Round 2 (workstream B, 2026-11-21): several cheap MLLM sources in one WBF

The MLLM boxes come from prompt v2 (class names as a JSON list), `--effort low` and the
`--lenient` parse; see [`mllm_alone.md`](mllm_alone.md) §2b.

Fusion: WBF at IoU 0.7. The weights were frozen on the full dev set (472 images):

| Fusion | dev mAP |
|---|---:|
| `five`:5 + ML4:1 | 24.20 |
| `five`:5 + ML4:2 | 23.85 |
| `five`:5 + ML4:5 | 23.10 |
| `five`:5 + ML4:1 + Q122:1 | 25.01 |
| `five`:5 + ML4:1 + Q122:1 + GLM:1 | 25.46 |
| `five`:5 + ML4:1 + Q122:1 + GLM:0.5 | 25.47 |

The tie at GLM 0.5 / 1 was resolved at W 1.

**Full test:**

| Pipeline | mAP | AP50 | Aerial | Doc | Flora | Indus. | Lab | Misc | Sport | median | p10 | p90 | # ds < 1 | JSON |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `five` + Q122 (round 1) | 24.14 | 39.45 | 29.3 | 22.0 | 38.4 | 18.2 | 5.8 | 25.1 | 22.9 | 19.9 | 2.3 | 49.1 | 7 | `zs_five_mllmq122_all_test` |
| `five` + ML4 v2 (5:1) | 25.77 | 43.24 | 30.5 | 25.6 | 38.4 | 19.2 | 9.4 | 27.4 | 24.2 | 21.5 | 5.5 | 51.5 | 4 | `zs_five_mllmml4v2_all_test` |
| `five` + Q122 + ML4 v2 (5:1:1) | 26.52 | 44.22 | 31.1 | 26.0 | 39.5 | 20.5 | 8.8 | 28.2 | 25.3 | 22.2 | 5.7 | 51.1 | 3 | `zs_five_q122_ml4v2_all_test` |
| **`five` + Q122 + ML4 v2 + GLM v2 (5:1:1:1)** | **27.35** | 45.85 | 30.9 | 27.2 | 40.0 | 21.7 | 9.4 | 29.4 | 26.8 | 23.0 | 6.0 | 52.4 | 3 | `zs_five_q122_ml4v2_glmv2_all_test` |

- Cost: `five` + Qwen 122B (1.50 GPU-s/image), plus about $0.0057 per image of API (ML4 + GLM).
- Card: `../../pipeline_cards/five_q122_ml4v2.md` (§13 = the 4-source variant). Distribution:
  `report/dist_docs_b2.json`.

**mt5:**

| Pipeline | mt5 mAP |
|---|---:|
| `five` + ML4 v2 | 33.32 (v1, W 1: 33.88) |
| `five` + Q122 + ML4 v2 | 34.23 |
| 4-source | 35.05 |
| `five` + Sonnet v2 (W 5) | 36.18 |
| **`five` + Sonnet v2 + ML4 v2 (5:5:1)** | **37.24** (AP50 59.05) |

- With Sonnet boxes in the fusion, adding GLM (41.97 vs 42.45 on dev50) or Qwen 122B (42.55 vs
  44.02) does not help.

**Dropped:**

- **MLLM-guided re-scoring.** Keep `five`'s boxes and only re-score them with the MLLM:
  +0.9 on dev, −1.25 on the full test (22.89 vs 24.14). WBF's averaging with the tighter MLLM
  boxes matters, because `five`'s top boxes are too large on test.
- **Set-verifier on top of the fusion.** It adds nothing once the MLLM boxes are fused
  ([`verifier.md`](verifier.md) §8).
- **Tiling:** +0.2 for `five` + ML4 on mt5.

## 6. Distribution over the 100 datasets

- With the fusion, the median dataset rises more than the mean:
  - mt5: 24.5 → 34.9 with Sonnet;
  - full test: 17.1 → 19.9 with Qwen 122B.
- The number of datasets below 1 mAP drops: mt5 6 → 2 (Sonnet, Mistral); full test 9 → 7.
- At its chosen weight, every `five` + MLLM fusion is at least as good as `five` in every domain on
  mt5, even though every MLLM alone is at or below SAM 3 on Aerial.

## 7. Why it works, and failure modes

- **Complementary errors.**
  - `five` has the boxes (same-class recall 74% on mt5) but ranks them badly: 109 background
    false positives per ground-truth box.
  - The MLLM ranks well but proposes few, loose boxes.
  - The fusion keeps `five`'s recall and borrows part of the MLLM's ranking. It closes about 1/3
    of `five`'s ranking gap (27.9 → 35.9, against 50.0 with oracle scores).
- **The gain is mostly a scoring gain.** AP50 rises 42.4 → 56.2 (+13.9) while mAP rises +8.0.
- **Failure modes:**
  - Too high a weight for a weak MLLM hurts: GPT at W 5 loses 6.9 mAP on Aerial.
  - The boxes stay loose where both sources are loose. AP50 − mAP is still about 20 points.
  - Hopeless datasets stay hopeless: canalstenosis, xray and nih-xray are at about 0 for every
    source.
  - Prompt-bug datasets (peixos-fish, orgharvest) get no help from the MLLM.
  - `five` alone holds the boxes on dense images where the MLLM lists few objects.
- On the same 187 mt2 images, this one-call fusion (`five` + Sonnet, 38.6) beats both Claude agents
  (C2 37.5, C1 35.6). See [`agents.md`](agents.md).

## 8. Cost

- Cost = `five` (0.84 GPU-s/image) plus the MLLM.
- Qwen 122B: +0.66 GPU-s, so 1.50 GPU-s/image in total.
- Mistral L4: $0.0035/image, about $50 for the full test. This is the cheapest strong API option,
  but it sends the images to an API.
- Sonnet: $0.011/image (API-list equivalent).

## 9. Pending / to refresh

- **Workstream B:** done (§5b).
- **Workstream A** (still running): box tightening of MLLM / fused boxes with SAM 3 box prompts;
  recombination of the winners on the full test. Notes: `../../ws/A.md`.
