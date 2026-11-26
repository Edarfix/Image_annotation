# mmgdino_l: MM-Grounding-DINO-L alone, all class names in one caption

Status: full test done. Owner workstream: A (card written 2026-11-19; run 2026-10-31). Date: 2026-11-19.

## 1. Setting
zero-shot (class names only, D4). The detector sees one test image and the dataset's raw class
names. No dataset name, no labels, no other images.

## 2. How it works
1. `scripts/sota/propose.py --model mmgdino_l` (vLLM container + overlay venv with
   **transformers 4.57.6**, `SOTA_PY=.envs/Image_annotation__arm-container-tf457/bin/python`;
   transformers 5.13 shifts the boxes, LOG 2026-10-31). All class names are lower-cased and joined
   into one caption `"name1. name2. ..."`, split into chunks under ~250 tokens. Per chunk: one
   forward; class score of a query = mean of the sigmoid token logits over that class's tokens
   (mmdet's `convert_grounding_to_cls_scores`); top 300 (query, class) pairs per chunk, kept above
   0.01; at most 500 boxes per image.
2. `scripts/sota/evaluate.py` (official protocol).

```bash
SOTA_PY=/lustre/work/pdl16831/udlf0da1f/.envs/Image_annotation__arm-container-tf457/bin/python \
  sbatch --gres=gpu:1 --time=01:30:00 scripts/sota/propose.sbatch mmgdino_l @research/rf100vl_sota/lists/all.txt --splits valid,test
uv run python scripts/sota/evaluate.py --pred cache/sota/proposals/mmgdino_l --split test --group all --name zs_mmgdino_l
```
Predictions: `cache/sota/proposals/mmgdino_l/<dataset>/test.jsonl`.

## 3. Models
`openmmlab-community/mm_grounding_dino_large_all`, snapshot `0445d0a0ae5f0fa6be689cf7243d4d0ef4ba7de0`; `MMGroundingDinoForObjectDetection` (transformers 4.57.6), fp32, 1 × B200, batch of 1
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
dev 14.72 with it; boxes shifted with 5.13).

## 8. Evaluation data
dev (472 images), full test (14,446 images), mt2 / mt5 / mt10 (subsets of the full-test
predictions). No failure.

## 9. Performance
| Eval set | mAP | AP50 | Aerial | Document | Flora/Fauna | Industrial | Lab Imaging | Misc | Sport | results JSON |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| full_test | 15.86 | 25.19 | 22.1 | 8.0 | 28.4 | 10.4 | 2.1 | 18.2 | 13.3 | results/zs_mmgdino_l_all_test.json |
| mt10 | 19.25 | 29.41 | 25.7 | 10.1 | 33.9 | 12.8 | 2.6 | 22.2 | 18.8 | results/zs_mmgdino_l_mt10_all_test.json |
| mt5 | 22.82 | 33.57 | 28.0 | 13.4 | 38.9 | 17.0 | 4.7 | 25.3 | 21.7 | results/zs_mmgdino_l_mt5_all_test.json |
| mt2 | 25.99 | 38.55 | 29.4 | 23.9 | 41.2 | 18.1 | 6.0 | 30.4 | 26.0 | results/zs_mmgdino_l_mt2_all_test.json |
| dev | 14.72 | 18.71 | 19.6 | 1.1 | 48.5 | 4.4 | 0.0 | – | – | results/zs_mmgdino_l_dev_valid.json |

Published: MM-Grounding-DINO-L 15.7 (RF100-VL paper; FT-FSOD Tab. 3). Ours 15.86 reproduces it. Same images: SAM 3 15.37 full test / 20.19 mt5; `five` 21.56 / 27.91.

## 10. Distribution over the 100 datasets
**zs_mmgdino_l_all_test** (n = 100, mean 15.86)

| min | p10 | p25 | median | p75 | p90 | max | # < 0.01 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.0 | 0.4 | 2.6 | 10.6 | 24.9 | 39.5 | 73.4 | 2 |

- best 5: penguin-finder-seg 73.4, countingpills 64.6, deepfruits 63.5, trail-camera 60.5, grapes-5 53.3
- worst 5: canalstenosis 0.0, ufba-425 0.0, nih-xray 0.0, deeppcb 0.0, xray 0.0

**zs_sam3_all_test** (n = 100, mean 15.37)

| min | p10 | p25 | median | p75 | p90 | max | # < 0.01 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.0 | 0.0 | 2.5 | 7.6 | 23.8 | 38.2 | 75.4 | 8 |

- best 5: penguin-finder-seg 75.4, tomatoes-2 72.3, signatures 60.2, dataconvert 57.7, trail-camera 54.7
- worst 5: circuit-voltages 0.0, grass-weeds 0.0, peixos-fish 0.0, cable-damage 0.0, canalstenosis 0.0


zs_mmgdino_l_all_test - zs_sam3_all_test on 100 datasets: zs_mmgdino_l_all_test better on 49, worse on 43 (|diff| > 0.05)
**diff zs_mmgdino_l_all_test - zs_sam3_all_test** (n = 100, mean 0.49)

| min | p10 | p25 | median | p75 | p90 | max |
|---:|---:|---:|---:|---:|---:|---:|
| -44.4 | -7.9 | -2.4 | 0.0 | 2.9 | 10.8 | 38.9 |

- best 5: grapes-5 38.9, label-printing-defect-version-2 34.3, grass-weeds 29.2, deepfruits 23.5, aerial-cows 19.9
- worst 5: signatures -44.4, roboflow-trained-dataset -31.7, tomatoes-2 -24.7, zebrasatasturias -21.5, crystal-clean-brain-tumors-mri-dataset -17.0

Produced by `python scripts/sota/dataset_distribution.py results/zs_mmgdino_l_all_test.json results/zs_sam3_all_test.json --markdown` (per-dataset values in the results JSON).

## 11. Cost
Inference 3129 GPU-s for the 14,446 test images = **0.217 GPU-s/image** on one B200, batch 1 (sum of the
per-dataset times printed by `propose.py`, model load excluded; `scripts/sota/efficiency.py`).
No tokens.

## 12. Failure modes and reading
- Medical / x-ray / PCB datasets with code-like names stay at 0 (canalstenosis, nih-xray, deeppcb,
  ufba-425, xray).
- Per-dataset results differ a lot from SAM 3 (see the difference table): e.g. signatures and
  tomatoes-2 are far better with SAM 3, grapes-5 and label-printing-defect far better with
  MM-GDINO. Complementarity is what the fusions (`eff3`, `five`) exploit.
