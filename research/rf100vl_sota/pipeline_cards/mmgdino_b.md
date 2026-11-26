# mmgdino_b: MM-Grounding-DINO-B alone, all class names in one caption

Status: full test done. Owner workstream: A (card written 2026-11-19; run 2026-10-31). Date: 2026-11-19.

## 1. Setting
zero-shot (class names only, D4). The detector sees one test image and the dataset's raw class
names. No dataset name, no labels, no other images.

## 2. How it works
1. `scripts/sota/propose.py --model mmgdino_b` (vLLM container + overlay venv with
   **transformers 4.57.6**, `SOTA_PY=.envs/Image_annotation__arm-container-tf457/bin/python`;
   transformers 5.13 shifts the boxes, LOG 2026-10-31). All class names are lower-cased and joined
   into one caption `"name1. name2. ..."`, split into chunks under ~250 tokens. Per chunk: one
   forward; class score of a query = mean of the sigmoid token logits over that class's tokens
   (mmdet's `convert_grounding_to_cls_scores`); top 300 (query, class) pairs per chunk, kept above
   0.01; at most 500 boxes per image.
2. `scripts/sota/evaluate.py` (official protocol).

```bash
SOTA_PY=/lustre/work/pdl16831/udlf0da1f/.envs/Image_annotation__arm-container-tf457/bin/python \
  sbatch --gres=gpu:1 --time=01:30:00 scripts/sota/propose.sbatch mmgdino_b @research/rf100vl_sota/lists/all.txt --splits valid,test
uv run python scripts/sota/evaluate.py --pred cache/sota/proposals/mmgdino_b --split test --group all --name zs_mmgdino_b
```
Predictions: `cache/sota/proposals/mmgdino_b/<dataset>/test.jsonl`.

## 3. Models
local copy `/lustre/work/pdl16831/shared/models/hf_local/mmgdino_base` (HF-format MM-GDINO base; TODO(verify) source repo id and revision); `MMGroundingDinoForObjectDetection` (transformers 4.57.6), fp32, 1 × B200, batch of 1
image. Licence: MM-Grounding-DINO is released under Apache-2.0 by OpenMMLab (TODO(verify) on the
HF model card of this exact checkpoint). Input resolution: the processor default (shortest side
800, longest ≤ 1333; TODO(verify) the processor config).

## 4. Prompt(s)
No language-model prompt. Caption template (`propose.py`, `MMGDinoProposer._prepare`):
`"{name_1}. {name_2}. ... {name_k}."` with names stripped and lower-cased, chunked at 250 tokens.

## 5. What the model has in context for one image
The image (processor-resized) and the caption chunk holding the raw class names (all classes of
the dataset, possibly across several chunks). Nothing else (no dataset name, no labels, no other
images).

## 6. Tools and sandbox
None.

## 7. Calibration
None for this pipeline (threshold 0.01, top-300 per chunk, 500 per image are "keep everything"
caps for later fusion). The only decision made on dev was the transformers version (4.57.6:
dev 14.19 with it; boxes shifted with 5.13).

## 8. Evaluation data
dev (472 images), full test (14,446 images), mt2 / mt5 / mt10 (subsets of the full-test
predictions). No failure.

## 9. Performance
| Eval set | mAP | AP50 | Aerial | Document | Flora/Fauna | Industrial | Lab Imaging | Misc | Sport | results JSON |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| full_test | 13.51 | 21.51 | 19.6 | 7.7 | 24.0 | 7.9 | 1.7 | 15.6 | 12.7 | results/zs_mmgdino_b_all_test.json |
| mt10 | 16.47 | 25.11 | 23.6 | 9.3 | 28.1 | 9.7 | 2.2 | 20.4 | 16.7 | results/zs_mmgdino_b_mt10_all_test.json |
| mt5 | 19.31 | 28.62 | 24.5 | 12.5 | 32.8 | 12.1 | 3.9 | 22.6 | 21.0 | results/zs_mmgdino_b_mt5_all_test.json |
| mt2 | 23.21 | 34.37 | 21.1 | 26.8 | 35.2 | 15.2 | 5.1 | 29.7 | 27.1 | results/zs_mmgdino_b_mt2_all_test.json |
| dev | 14.19 | 18.53 | 19.8 | 1.1 | 45.9 | 4.1 | 0.0 | – | – | results/zs_mmgdino_b_dev_valid.json |

No published RF100-VL number for the base model. Same images: SAM 3 15.37 full test / 20.19 mt5; `five` 21.56 / 27.91.

## 10. Distribution over the 100 datasets
**zs_mmgdino_b_all_test** (n = 100, mean 13.51)

| min | p10 | p25 | median | p75 | p90 | max | # < 0.01 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.0 | 0.4 | 2.2 | 7.0 | 19.6 | 36.4 | 71.1 | 2 |

- best 5: penguin-finder-seg 71.1, deepfruits 60.3, trail-camera 53.9, countingpills 50.0, into-the-vale 43.6
- worst 5: canalstenosis 0.0, nih-xray 0.0, deeppcb 0.0, ufba-425 0.0, xray 0.0

**zs_sam3_all_test** (n = 100, mean 15.37)

| min | p10 | p25 | median | p75 | p90 | max | # < 0.01 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.0 | 0.0 | 2.5 | 7.6 | 23.8 | 38.2 | 75.4 | 8 |

- best 5: penguin-finder-seg 75.4, tomatoes-2 72.3, signatures 60.2, dataconvert 57.7, trail-camera 54.7
- worst 5: circuit-voltages 0.0, grass-weeds 0.0, peixos-fish 0.0, cable-damage 0.0, canalstenosis 0.0


zs_mmgdino_b_all_test - zs_sam3_all_test on 100 datasets: zs_mmgdino_b_all_test better on 38, worse on 54 (|diff| > 0.05)
**diff zs_mmgdino_b_all_test - zs_sam3_all_test** (n = 100, mean -1.86)

| min | p10 | p25 | median | p75 | p90 | max |
|---:|---:|---:|---:|---:|---:|---:|
| -46.5 | -10.0 | -3.7 | -0.5 | 1.2 | 5.8 | 32.9 |

- best 5: label-printing-defect-version-2 32.9, grapes-5 23.2, deepfruits 20.3, pig-detection 14.6, human-detection-in-floods 10.1
- worst 5: signatures -46.5, tomatoes-2 -33.6, roboflow-trained-dataset -31.2, dataconvert -21.7, tube -21.6

Produced by `python scripts/sota/dataset_distribution.py results/zs_mmgdino_b_all_test.json results/zs_sam3_all_test.json --markdown` (per-dataset values in the results JSON).

## 11. Cost
Inference 1814 GPU-s for the 14,446 test images = **0.126 GPU-s/image** on one B200, batch 1 (sum of the
per-dataset times printed by `propose.py`, model load excluded; `scripts/sota/efficiency.py`).
No tokens.

## 12. Failure modes and reading
- Medical / x-ray / PCB datasets with code-like names stay at 0 (canalstenosis, nih-xray, deeppcb,
  ufba-425, xray).
- Per-dataset results differ a lot from SAM 3 (see the difference table): e.g. signatures and
  tomatoes-2 are far better with SAM 3, grapes-5 and label-printing-defect far better with
  MM-GDINO. Complementarity is what the fusions (`eff3`, `five`) exploit.
