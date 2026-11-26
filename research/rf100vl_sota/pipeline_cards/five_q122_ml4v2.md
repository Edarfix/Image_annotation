# five_q122_ml4v2: WBF of `five` + Qwen3.5-122B boxes + Mistral Large 4 boxes (prompt v2, low effort)

Status: full test done. Owner workstream: B. Date: 2026-11-21.
Variant with Claude Sonnet boxes (`five_son_ml4v2`, mt5 only): §9. **4-source variant `five_q122_ml4v2_glmv2`
(+ GLM 5.3 flash v2 boxes): full test 27.35, the current zero-shot full-test best: §13.**

## 1. Setting
Zero-shot: class names only, plus the image. No dataset name, split, labels or other images.

## 2. How it works
1. `five` (card [five](five.md)): WBF of 5 detector sources, unchanged.
2. Qwen3.5-122B-A10B, one call per image, prompt v1 (round-1 full-test run, `proposals/mllm_q122`).
3. Mistral Large 4, one call per image, **prompt v2**, `reasoning_effort low`, lenient label parse
   (`proposals/mllm_B2_ml4_v2low`):
   ```bash
   python3 scripts/sota/mllm_detect.py --backend mistral --model mistral-large-4 --tag B2_ml4_v2low \
     --coords rel1000_explicit --prompt-file prompts/mllm_detect_v2.json --effort low --lenient \
     --split test --datasets @research/rf100vl_sota/lists/all.txt --concurrency 8 --dataset-workers 6
   ```
4. WBF (IoU 0.7; fused score = mean over sources of each source's best score in the cluster):
   ```bash
   python3 scripts/sota/fuse.py --src cache/sota/fused/five:5 --src cache/sota/proposals/mllm_q122:1 \
     --src cache/sota/proposals/mllm_B2_ml4_v2low:1 --out cache/sota/fused/five_q122_ml4v2 --split test --group all --iou 0.7
   ```
Reproduce steps 3-4 and the scores: `logs/rfvl_B/r2_test_ml4.sh`, `logs/rfvl_B/r2_fulltest_score.sh`.

## 3. Models
- `five` detectors: see [five](five.md) (B200).
- Qwen3.5-122B-A10B: vLLM, 2 B200 (TP 2), temp 0, no thinking, image long side ≤ 1280, rel1000 coords.
- `mistral-large-4` (Mistral API, public data only): temp 0, top_p 1, `reasoning_effort` "low" (the API
  refuses "none"; the default effort reasoned up to the 8192-token cap on some images), max_tokens 8192,
  image long side ≤ 1280 (JPEG q92), coords 0-1000 stated in the prompt.

## 4. Prompt(s)
`scripts/sota/prompts/mllm_detect_v2.json`, user message only (no system prompt):
```text
Locate every instance that belongs to the following categories: {names}. Report bbox coordinates in JSON format. Coordinates are relative to the image size, from 0 to 1000.
Answer with a JSON list of {"bbox_2d": [x1, y1, x2, y2], "label": <category>, "score": <your confidence from 0 to 1>}, one entry per instance, and an empty list if there is none. Use exactly one of the category names of this list as "label".
```
`{names}` = JSON list of the raw class names (`["peix", "taca"]`). v1 (Qwen) sent `'peix, taca'`, which some
models answered as one label.
Lenient parse (`mllm_detect.match_label`): exact normalised name, else singular/plural-insensitive, else the
unique class name contained in the label; ambiguous labels dropped.

## 5. What the model has in context for one image
The image (long side ≤ 1280) and the text above. Not: dataset name, split, file path, labels, other images,
tools, internet. `five` / Qwen boxes are not shown to Mistral (independent sources, fused afterwards).

## 6. Tools and sandbox
None (single API call per image).

## 7. Calibration (dev only)
- Prompt v1 vs v2 vs v2+effort low (ML4, 472 dev images, same images): 16.10 / 15.73 / **17.54**
  (`ws/B.md`, `scripts/sota/tmp/b2_cmp.py`).
- Lenient parse: dev alone 16.57 -> 16.48, fused unchanged (no-harm).
- Fusion weights on full dev (`five` 20.35): five:5 + ML4:1 24.20 (W2 23.85, W5 23.10); five:5 + ML4:W1 +
  Qwen:W2: (1,1) **25.01**, (2,1) 24.34, (1,2) 24.04, (2,2) 24.23 -> (1,1) frozen.

## 8. Evaluation data
Full test, 14,446 images, 100 datasets: 0 failed calls, 0 voided; ML4 empty answers rare (1 of 472 on dev
hit the token cap). mt5 / mt2 = subsets of the same predictions.

## 9. Performance
| Pipeline | full test mAP | AP50 | mt5 | mt2 | results JSON |
|---|---:|---:|---:|---:|---|
| `five` | 21.56 | 35.05 | 27.91 | 31.30 | `results/zs_five_all_test.json` |
| `five` + Qwen122 (previous best) | 24.14 | 39.45 | 31.68 | | `results/zs_five_mllmq122_all_test.json` |
| Mistral L4 v2 low alone | 16.48 | 31.72 | 22.88 | 25.03 | `results/zs_mllm_ml4v2_all_test.json` |
| `five` + ML4 v2 | 25.77 | 43.24 | 33.32 | 37.28 | `results/zs_five_mllmml4v2_all_test.json` |
| **`five` + Qwen122 + ML4 v2** | **26.52** | **44.22** | 34.23 | 36.92 | `results/zs_five_q122_ml4v2_all_test.json` |

Per domain (full test): Aerial 31.1, Document 26.0, Flora/Fauna 39.5, Industrial 20.5, Lab 8.8, Misc 28.2,
Sport 25.3. ML4 v2 alone (16.48) is the best single zero-shot model on the full test (MM-GDINO-L 15.86,
SAM 3 15.37, published best 15.7).

Variant with Claude Sonnet 5.5 boxes (prompt v2, pixel coords, `mllm_B2_sonnet_v2`), mt5 only:
`five`:5 + Sonnet v2:5 + ML4:1 = **37.24** (AP50 59.05) vs `five` + Sonnet v1 35.88 (round-1 best on mt5);
Sonnet v2 alone 30.83 (v1 29.73). `results/B/B2_five_sonnetv2_ml4_mt5_all_test.json`. Weights frozen on dev50
(44.02 vs 41.40).

## 10. Distribution over the 100 datasets
`results/B/summary_B2_fulltest.json` (`dist_report.py`): min 0.0, p10 5.7, median 22.2, p90 51.1, max 78.2,
3 datasets < 1 mAP (`five` + Qwen122: p10 2.3, median 19.9, 7 < 1). Up on 66 datasets, down on 7 vs
`five` + Qwen122. Largest gains: water-meter +19.3, circuit-voltages +12.2, deeppcb +9.6, ufba-425 +9.1,
x-ray-id +8.8. Worst datasets: canalstenosis 0.0, xray 0.3, l10ul502 0.5, train 1.3, varroa-mites 1.6.

## 11. Cost
`five` 0.842 GPU-s/image + Qwen122 0.66 GPU-s/image + Mistral L4: $50.2 for the full test at the
upper-bound list price ($1.36 / $4.18 per M tokens in / out; 15.9M in, 6.8M out; $0.0035/image), ~1.5 h
wall time at 48 parallel requests.

## 12. Failure modes and reading
- The ML4 source is independent of the Qwen one: their errors are partly uncorrelated, so a third source
  adds +0.75 over the best two-source fusion; most of the gain comes from datasets where the detectors box
  the wrong concept (water meter digits, circuit voltages, PCB defects).
- Boxes stay loose (AP50 - mAP = 17.7); medical / x-ray datasets stay near 0.
- Tiling for crowded images (+0.35 on mt5) and an ML4 set-verifier of `five` (+1.2 on dev50, does not stack
  with strong MLLM boxes) were not worth their cost (`ws/B.md`).

## 13. 4-source variant: + GLM 5.3 flash boxes (`five_q122_ml4v2_glmv2`, 2026-11-21)
- GLM 5.3 flash (`zai-glm-5-3-flash`, Mistral API), same prompt v2, `reasoning_effort low`, pixel coordinates
  (" The image is {w} x {h} pixels; give coordinates in pixels."), max_tokens 16384, lenient parse, long side ≤ 1280.
- WBF `five`:5 + Qwen122:1 + ML4 v2:1 + GLM v2:1, IoU 0.7 (`logs/rfvl_B/r2_test_glm.sh`).
- Dev (472): GLM alone 17.08; 4-way W 0.5 / 1 = 25.47 / 25.46 vs 3-way 25.01 -> W 1 frozen.
- Full test: GLM v2 alone 13.07 (AP50 26.21); **4-way 27.35** (AP50 45.85; mt5 35.05, mt2 37.33); per domain Aerial
  30.9, Document 27.2, Flora/Fauna 40.0, Industrial 21.7, Lab 9.4, Misc 29.4, Sport 26.8; per-dataset min 0.0, p10 6.0,
  median 23.0, p90 52.4, max 78.3, 3 datasets < 1. `results/zs_five_q122_ml4v2_glmv2_all_test.json`,
  `results/zs_mllm_glmv2_all_test.json`, `results/B/summary_B2_fulltest.json`.
- Cost: + $17.5 (GLM full test, upper-bound price $0.30 / $1.00 per M tokens; $0.0012/image).
