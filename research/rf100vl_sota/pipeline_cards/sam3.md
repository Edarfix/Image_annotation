# sam3: SAM 3 alone, one text prompt per class name (reproduction of the published zero-shot number)

Status: full test done. Owner workstream: A (card written 2026-11-19; run 2026-10-31). Date: 2026-11-19.

## 1. Setting
zero-shot (class names only, D4). The detector sees one test image and the dataset's raw class
names (category order of the COCO file). No dataset name, no labels, no other images.

## 2. How it works
1. `scripts/sota/propose.py --model sam3` (in the vLLM container, transformers 5.13): per image,
   the vision features are computed once, then every class name is a separate text prompt
   (batches of 16 prompts per forward, `--batch 16`). Box score = sigmoid(class logit) ×
   sigmoid(presence logit); boxes kept above 0.01 (`--threshold`), at most 500 per image sorted
   by score (`--max-per-image`). Masks are not upsampled (box-only post-processing, avoids OOM).
2. `scripts/sota/evaluate.py` (official protocol, COCO mAP, maxDets 500, mean over 100 datasets).

```bash
sbatch --gres=gpu:1 --time=01:30:00 scripts/sota/propose.sbatch sam3 @research/rf100vl_sota/lists/all.txt --splits valid,test
uv run python scripts/sota/evaluate.py --pred cache/sota/proposals/sam3 --split test --group all --name zs_sam3
```
Predictions: `cache/sota/proposals/sam3/<dataset>/test.jsonl`.

## 3. Models
`facebook/sam3`, revision `3c879f39826c281e95690f02c7821c4de09afae7`, bf16, `Sam3Model` of
transformers 5.13, 1 × B200 (aarch64 node), batch of 1 image. Licence: SAM License (HF tag
"other"), TODO(verify) full text (configs/models/sam3.yaml). Input resolution: the Sam3Processor
default (TODO(verify) exact size; the image is not tiled).

## 4. Prompt(s)
No language-model prompt. The text prompt of SAM 3 is the raw class name, verbatim, one per
forward slot (`propose.py`, `Sam3Proposer.__call__`: `self.proc(text=list(chunk))`).

## 5. What the model has in context for one image
The image (processor-resized), and one class name per prompt slot (raw names, as written by the
annotators). Nothing else: no dataset name, no other class names in the same slot, no labels,
no other images, no internet.

## 6. Tools and sandbox
None (single forward pass per prompt batch).

## 7. Calibration
None tuned for this pipeline: score threshold 0.01 and 500 boxes/image are "keep everything" caps
for later fusion (mAP is computed from the ranked list). Box-only post-processing replaced mask
post-processing after 6 datasets ran out of memory (LOG 2026-10-31).

## 8. Evaluation data
dev (valid of the 5 dev datasets, 472 images), full test (100 datasets, 14,446 images), mt2 / mt5 /
mt10 (subsets of the same full-test predictions). No failure: every image has a prediction record.

## 9. Performance
| Eval set | mAP | AP50 | Aerial | Document | Flora/Fauna | Industrial | Lab Imaging | Misc | Sport | results JSON |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| full_test | 15.37 | 26.34 | 22.1 | 11.6 | 24.3 | 10.7 | 2.9 | 18.0 | 12.8 | results/zs_sam3_all_test.json |
| mt10 | 18.75 | 30.33 | 28.5 | 14.7 | 27.8 | 13.7 | 3.2 | 22.9 | 15.0 | results/zs_sam3_mt10_all_test.json |
| mt5 | 20.19 | 32.07 | 31.0 | 15.2 | 29.2 | 16.6 | 3.9 | 23.0 | 15.4 | results/zs_sam3_mt5_all_test.json |
| mt2 | 23.51 | 37.30 | 35.1 | 18.8 | 32.0 | 19.6 | 5.4 | 28.6 | 18.7 | results/zs_sam3_mt2_all_test.json |
| dev | 16.22 | 21.27 | 21.1 | 1.5 | 52.5 | 6.0 | 0.0 | – | – | results/zs_sam3_dev_valid.json |

Published: SAM 3 15.2 (SAM 3 paper; 14.3 in FT-FSOD's run). Ours 15.37 reproduces it.
Reference `five` on the same images: 21.56 full test, 27.91 mt5.

## 10. Distribution over the 100 datasets
**zs_sam3_all_test** (n = 100, mean 15.37)

| min | p10 | p25 | median | p75 | p90 | max | # < 0.01 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.0 | 0.0 | 2.5 | 7.6 | 23.8 | 38.2 | 75.4 | 8 |

- best 5: penguin-finder-seg 75.4, tomatoes-2 72.3, signatures 60.2, dataconvert 57.7, trail-camera 54.7
- worst 5: circuit-voltages 0.0, grass-weeds 0.0, peixos-fish 0.0, cable-damage 0.0, canalstenosis 0.0

Produced by `python scripts/sota/dataset_distribution.py results/zs_sam3_all_test.json --markdown` (per-dataset values in the results JSON).

## 11. Cost
Inference 1,463 GPU-s for the 14,446 test images = **0.101 GPU-s/image** on one B200, batch 1
(sum of the per-dataset times printed by `propose.py`, model load excluded, ≈20 s per job;
`scripts/sota/efficiency.py`). No tokens, no API. Mx variant (Mistral-expanded names, 3–4
phrases per class): 0.152 GPU-s/image.

## 12. Failure modes and reading
- Raw class names that are codes or jargon get nothing: 8 datasets at ~0 mAP (circuit-voltages,
  grass-weeds, peixos-fish, cable-damage, canalstenosis…).
- Strong on natural objects with plain names (penguin-finder-seg 75.4, tomatoes-2 72.3).
- Complementary to MM-GDINO (per-dataset differences span −44 to +39 points), which is why
  fusing them helps (`eff3`, `five`).
