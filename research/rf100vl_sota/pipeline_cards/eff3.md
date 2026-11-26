# eff3: efficient detector fusion, WBF of SAM 3 + SAM 3 with LLM-expanded names + MM-GDINO-B

Status: full test done. Owner workstream: A (card written 2026-11-19; run 2026-10-31). Date: 2026-11-19.

## 1. Setting
zero-shot (class names only, D4). Detectors see one image and class names; the name-expansion
LLM sees only the class-name list of a dataset (no image, no dataset name, no labels).

## 2. How it works
1. Proposals (GPU, cached): `sam3` (raw names), `sam3_mx` (every phrase of the Mistral expansion
   prompted separately, boxes keep the class of their row), `mmgdino_b` (raw names); see the
   `sam3` / `mmgdino_b` cards for the detector details.
2. `sam3_mx` is first WBF-merged with itself (IoU 0.7) → `sam3_mx_self` (one class has 3–4 phrases).
3. WBF (`scripts/sota/fuse.py`, IoU 0.7, weights 1:1:1) of `sam3` + `sam3_mx_self` + `mmgdino_b`, per
   image and class. Fused box = score-weighted mean of the cluster; fused score = sum over sources
   of each source's best score in the cluster / sum of weights (a box seen by one source only is
   down-weighted). 500 boxes/image max. Recipe re-checked 2026-11-19: re-running the command below
   on dev gives byte-identical files.

```bash
uv run python fuse.py --src $P/sam3_mx:1 --out $F/sam3_mx_self --iou 0.7 --split test --group all
uv run python fuse.py --src $P/sam3:1 --src $F/sam3_mx_self:1 --src $P/mmgdino_b:1 --out $F/eff3 --iou 0.7 --split test --group all
uv run python evaluate.py --pred $F/eff3 --split test --group all --name zs_eff3
```
(`P=cache/sota/proposals`, `F=cache/sota/fused`, run from `scripts/sota/` after `source research/rf100vl_sota/env.sh`.)
Predictions: `cache/sota/fused/eff3/<dataset>/test.jsonl`.

## 3. Models
SAM 3 (`facebook/sam3` rev `3c879f39…`, transformers 5.13), MM-GDINO-B (local HF copy, transformers
4.57.6), both on 1 × B200, batch 1. Name expansion: `mistral-large-4` (Mistral API, text only).
Fusion on the x86 login-node CPU.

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

Detector "prompts": SAM 3 gets one name or phrase per prompt slot; MM-GDINO-B gets the caption
`"name1. name2. ..."` of raw names (see the `mmgdino_b` card).

## 5. What the model has in context for one image
SAM 3: the image + one class name (or one expanded phrase) per slot. MM-GDINO-B: the image + the
caption of all raw class names. The expansion LLM: only the dataset's class-name list. Nothing
has the dataset name, labels, other images or the internet.

## 6. Tools and sandbox
None.

## 7. Calibration
On dev (5 datasets, valid): WBF IoU 0.55 / 0.7 / 0.8 on SAM 3 + MM-GDINO-L → 17.19 / **17.87** /
17.78 (union 16.60); weights 2:1 17.36, 1:2 17.74 → 1:1. `eff3` = the cheapest 3-source mix
(no MM-GDINO-L): dev **19.48** (vs `five` 20.35). Expansion prompt written once, not tuned.

## 8. Evaluation data
dev (472 images), full test (14,446 images), mt2 / mt5 / mt10 subsets. No failure.

## 9. Performance
| Eval set | mAP | AP50 | Aerial | Document | Flora/Fauna | Industrial | Lab Imaging | Misc | Sport | results JSON |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| full_test | 20.07 | 33.56 | 25.9 | 18.3 | 32.3 | 14.0 | 4.0 | 21.3 | 19.7 | results/zs_eff3_all_test.json |
| mt10 | 23.65 | 37.47 | 30.4 | 21.2 | 36.8 | 17.5 | 4.0 | 26.4 | 23.0 | results/zs_eff3_mt10_all_test.json |
| mt5 | 26.62 | 40.84 | 33.9 | 25.5 | 40.4 | 20.3 | 6.1 | 28.1 | 26.3 | results/zs_eff3_mt5_all_test.json |
| mt2 | 29.88 | 46.20 | 32.9 | 37.1 | 40.5 | 22.3 | 8.7 | 35.2 | 31.9 | results/zs_eff3_mt2_all_test.json |
| dev | 19.48 | 25.18 | 27.3 | 2.7 | 56.6 | 10.8 | 0.0 | – | – | results/zs_eff3_dev_valid.json |

Same images: SAM 3 15.37 full test / 20.19 mt5; `five` 21.56 / 27.91.

## 10. Distribution over the 100 datasets
**zs_eff3_all_test** (n = 100, mean 20.07)

| min | p10 | p25 | median | p75 | p90 | max | # < 0.01 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.0 | 1.0 | 5.0 | 15.5 | 29.6 | 47.9 | 76.4 | 2 |

- best 5: penguin-finder-seg 76.4, tomatoes-2 76.1, signatures 63.9, dataconvert 62.2, countingpills 59.5
- worst 5: canalstenosis 0.0, deeppcb 0.0, ufba-425 0.0, x-ray-id 0.0, nih-xray 0.1

**zs_sam3_all_test** (n = 100, mean 15.37)

| min | p10 | p25 | median | p75 | p90 | max | # < 0.01 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.0 | 0.0 | 2.5 | 7.6 | 23.8 | 38.2 | 75.4 | 8 |

- best 5: penguin-finder-seg 75.4, tomatoes-2 72.3, signatures 60.2, dataconvert 57.7, trail-camera 54.7
- worst 5: circuit-voltages 0.0, grass-weeds 0.0, peixos-fish 0.0, cable-damage 0.0, canalstenosis 0.0


zs_eff3_all_test - zs_sam3_all_test on 100 datasets: zs_eff3_all_test better on 85, worse on 8 (|diff| > 0.05)
**diff zs_eff3_all_test - zs_sam3_all_test** (n = 100, mean 4.69)

| min | p10 | p25 | median | p75 | p90 | max |
|---:|---:|---:|---:|---:|---:|---:|
| -7.8 | 0.0 | 0.9 | 3.2 | 5.4 | 12.4 | 29.2 |

- best 5: label-printing-defect-version-2 29.2, pig-detection 26.7, thermal-cheetah 24.8, wb-prova 22.8, peixos-fish 18.3
- worst 5: truck-movement -7.8, electric-pylon-detection-in-rsi -2.1, sssod -1.6, roboflow-trained-dataset -1.1, water-meter -1.0

Produced by `python scripts/sota/dataset_distribution.py results/zs_eff3_all_test.json results/zs_sam3_all_test.json --markdown` (per-dataset values in the results JSON).

## 11. Cost
GPU (B200, batch 1, inference only, from the `propose.py` logs): SAM 3 0.101 + SAM 3 mx 0.152 +
MM-GDINO-B 0.126 = **0.379 GPU-s/image** (`scripts/sota/efficiency.py`). Name expansion: 100 Mistral
Large 4 calls for the 100 datasets (23.5k in / 352k out tokens, ≈ $1.5 at list price, LOG
2026-10-31), i.e. per dataset, not per image. WBF: CPU, a few minutes for the full test.

## 12. Failure modes and reading
- Fusion lifts 85 of 100 datasets over SAM 3 (median +3.2), with large gains where one source was
  blind (label-printing-defect +29, pig-detection +27, thermal-cheetah +25).
- Still ~0 on code-named medical / PCB datasets (canalstenosis, deeppcb, ufba-425, x-ray-id).
- The expansion can mislead (ufba-425 tooth number "26" → "no right turn sign", HANDOFF §4.7).
