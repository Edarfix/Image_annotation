# five: WBF of 5 detector sources (SAM 3, MM-GDINO-L, MM-GDINO-B, + SAM 3 / MM-GDINO-L with LLM-expanded names)

Status: full test done. Owner workstream: A (card written 2026-11-19; run 2026-10-31). Date: 2026-11-19.

## 1. Setting
zero-shot (class names only, D4). Detectors see one image and class names; the name-expansion
LLM sees only the class-name list of a dataset.

## 2. How it works
1. Proposals (GPU, cached): `sam3`, `mmgdino_l`, `mmgdino_b` (raw names) and `sam3_mx`,
   `mmgdino_l_mx` (every Mistral-expanded phrase prompted, boxes keep their class).
2. `sam3_mx` and `mmgdino_l_mx` are WBF-merged with themselves (IoU 0.7).
3. WBF (`fuse.py`, IoU 0.7, weights 1:1:1:1:1) of the 5 sources (same WBF as `eff3`: score-weighted
   mean box; score = mean over sources of each source's best score in the cluster).

```bash
scripts/sota/zs_top.sh test all fuse   # steps 2-3 + evaluate.py --name zs_five
```
Predictions: `cache/sota/fused/five/<dataset>/test.jsonl` (also `train` for the 100 datasets once the
distillation teacher runs, and `valid` for dev).

## 3. Models
SAM 3 (`facebook/sam3` rev `3c879f39…`), MM-GDINO-L (`openmmlab-community/mm_grounding_dino_large_all`
snapshot `0445d0a0…`), MM-GDINO-B (local HF copy, TODO(verify) source), each on 1 × B200, batch 1;
MM-GDINO under transformers 4.57.6. Name expansion: `mistral-large-4` (Mistral API).

## 4. Prompt(s)
Name expansion (shared by every `*_mx` source), `scripts/sota/expand_names.py`, variable `PROMPT`,
sent once per dataset as the single user message to `mistral-large-4` (Mistral API, temperature
0, top_p 1), `{names}` = the dataset's raw class names as lines `- <name>`, in category order:

```text
You help an open-vocabulary object detector (it understands short English noun phrases such as "red car" or "person wearing a helmet"). Below are the category names of ONE object-detection dataset, exactly as its annotators wrote them. Names can be codes, abbreviations, other languages or jargon. For each category, write up to 3 short alternative noun phrases (2-6 words) that describe what the object LOOKS like, so that the detector can find it. Use the other names of the list as context to infer the domain. Keep categories distinguishable from each other. If a name is already a clear visual noun, give close synonyms. Do not invent categories.

Categories:
{names}

Answer with JSON only: {"<category name>": ["phrase", ...], ...} with every category exactly once, spelled exactly as given.
```
Output: `research/rf100vl_sota/name_expansions/mistral-large-4.json` = `{dataset: [[name, alt1, alt2, alt3] per class]}`.
The LLM sees only the class-name list of one dataset (no dataset name, no image, no labels).

Detector inputs: see the `sam3` and `mmgdino_l` cards (one name/phrase per SAM 3 slot; caption
`"name1. name2. ..."` for MM-GDINO, with expanded phrases as extra caption entries for `_mx`).

## 5. What the model has in context for one image
Each detector: the image + class names (raw or expanded phrases). The expansion LLM: only the
dataset's class-name list. No dataset name, labels, other images, or internet anywhere.

## 6. Tools and sandbox
None.

## 7. Calibration
Dev only (5 datasets, valid): WBF IoU 0.7 (0.55 / 0.7 / 0.8 → 17.19 / **17.87** / 17.78 on 2 sources),
equal weights (2:1 and 1:2 were worse); source sets: 3 raw sources 18.47, `three_mx` 20.32,
`five` **20.35**. Swapping Mistral's names for GLM 5.3 or Claude Opus 5.5 names gave 19.70 / 19.96,
and all three name sets (9 sources) 20.21 (LOG 2026-11-02 evening): Mistral kept.

## 8. Evaluation data
dev (472 images), full test (14,446 images; held-out 95 datasets 21.66), mt2 / mt5 / mt10. No failure.

## 9. Performance
| Eval set | mAP | AP50 | Aerial | Document | Flora/Fauna | Industrial | Lab Imaging | Misc | Sport | results JSON |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| full_test | 21.56 | 35.05 | 27.9 | 18.5 | 35.1 | 14.9 | 4.4 | 22.5 | 21.8 | results/zs_five_all_test.json |
| mt10 | 25.27 | 39.25 | 35.2 | 21.6 | 39.2 | 18.1 | 4.6 | 26.9 | 26.7 | results/zs_five_mt10_all_test.json |
| mt5 | 27.91 | 42.35 | 36.4 | 25.2 | 42.8 | 20.8 | 6.8 | 28.8 | 29.3 | results/zs_five_mt5_all_test.json |
| mt2 | 31.30 | 47.25 | 35.5 | 37.5 | 42.5 | 23.1 | 9.7 | 36.5 | 33.8 | results/zs_five_mt2_all_test.json |
| dev | 20.35 | 25.91 | 30.0 | 3.9 | 57.6 | 10.2 | 0.0 | – | – | results/fz_five_dev_valid.json |

Published zero-shot best: MM-GDINO-L 15.7. Same images: SAM 3 15.37 full test / 20.19 mt5.

## 10. Distribution over the 100 datasets
**zs_five_all_test** (n = 100, mean 21.56)

| min | p10 | p25 | median | p75 | p90 | max | # < 0.01 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.0 | 1.2 | 5.4 | 17.1 | 32.1 | 49.6 | 77.8 | 1 |

- best 5: penguin-finder-seg 77.8, tomatoes-2 76.5, countingpills 64.6, signatures 64.4, dataconvert 61.6
- worst 5: canalstenosis 0.0, ufba-425 0.0, deeppcb 0.1, nih-xray 0.1, x-ray-id 0.1

**zs_sam3_all_test** (n = 100, mean 15.37)

| min | p10 | p25 | median | p75 | p90 | max | # < 0.01 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.0 | 0.0 | 2.5 | 7.6 | 23.8 | 38.2 | 75.4 | 8 |

- best 5: penguin-finder-seg 75.4, tomatoes-2 72.3, signatures 60.2, dataconvert 57.7, trail-camera 54.7
- worst 5: circuit-voltages 0.0, grass-weeds 0.0, peixos-fish 0.0, cable-damage 0.0, canalstenosis 0.0


zs_five_all_test - zs_sam3_all_test on 100 datasets: zs_five_all_test better on 87, worse on 7 (|diff| > 0.05)
**diff zs_five_all_test - zs_sam3_all_test** (n = 100, mean 6.18)

| min | p10 | p25 | median | p75 | p90 | max |
|---:|---:|---:|---:|---:|---:|---:|
| -5.0 | 0.0 | 1.7 | 4.3 | 7.1 | 16.3 | 31.2 |

- best 5: grass-weeds 31.2, pig-detection 30.5, label-printing-defect-version-2 29.5, wb-prova 29.0, grapes-5 27.5
- worst 5: truck-movement -5.0, sssod -3.6, roboflow-trained-dataset -1.7, water-meter -1.2, dentalai -0.9

Produced by `python scripts/sota/dataset_distribution.py results/zs_five_all_test.json results/zs_sam3_all_test.json --markdown` (per-dataset values in the results JSON).

## 11. Cost
GPU (B200, batch 1, inference only): SAM 3 0.101 + MM-GDINO-L 0.217 + MM-GDINO-B 0.126 + SAM 3 mx
0.152 + MM-GDINO-L mx 0.246 = **0.842 GPU-s/image** (`scripts/sota/efficiency.py`). Name expansion
≈ $1.5 once for the 100 datasets. WBF on CPU.

## 12. Failure modes and reading
- +6.2 mAP over SAM 3 on average; 87 datasets up, 7 down (truck-movement −5.0, sssod −3.6).
- Code-named classes (ufba-425, canalstenosis) and some x-ray / PCB sets stay ~0: no detector
  recognises the concept and the expansion cannot know it.
- The fused score is a consensus score: boxes found by one detector only drop in rank. The
  verifier and MLLM-boxes pipelines build on this list.
