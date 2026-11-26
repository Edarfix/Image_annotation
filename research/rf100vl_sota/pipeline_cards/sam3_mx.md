# sam3_mx: SAM 3 prompted with the class name and its LLM-expanded phrases, merged by self-WBF

Status: full test done (scored 2026-11-19 from the 2026-10-31 proposals). Owner workstream: A. Date: 2026-11-19.

## 1. Setting
zero-shot (class names only, D4). SAM 3 sees one image and phrases; the expansion LLM sees only
the class-name list of a dataset (no image, no dataset name, no labels).

## 2. How it works
1. Name expansion once per dataset (Mistral Large 4, prompt below) → `[name, alt1, alt2, alt3]`
   per class.
2. `propose.py --model sam3 --names-file .../mistral-large-4.json --tag mx`: every phrase
   (original name included) is a separate SAM 3 text prompt; its boxes keep the class of its row
   (score > 0.01, ≤ 500 per image).
3. Self-WBF (`fuse.py --src sam3_mx:1 --iou 0.7`): boxes of the same class found by several
   phrases are merged (score-weighted mean box; score = the best score in the cluster, since there
   is a single source of weight 1).

```bash
sbatch --gres=gpu:1 --time=02:00:00 scripts/sota/propose.sbatch sam3 @research/rf100vl_sota/lists/all.txt --splits test \
  --names-file research/rf100vl_sota/name_expansions/mistral-large-4.json --tag mx
uv run python fuse.py --src $P/sam3_mx:1 --out $F/sam3_mx_self --iou 0.7 --split test --group all
uv run python evaluate.py --pred $F/sam3_mx_self --split test --group all --name zs_sam3_mx
```
Predictions: `cache/sota/fused/sam3_mx_self/<dataset>/test.jsonl` (raw per-phrase boxes:
`cache/sota/proposals/sam3_mx`).

## 3. Models
SAM 3 (`facebook/sam3` rev `3c879f39…`, bf16, transformers 5.13, 1 × B200, batch 1); name
expansion `mistral-large-4` (Mistral API, text only, temperature 0).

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

SAM 3 text prompt: each phrase verbatim, one per slot.

## 5. What the model has in context for one image
SAM 3: the image (processor-resized) and one phrase per prompt slot. Expansion LLM: the
dataset's raw class names only. No dataset name, labels, other images or internet.

## 6. Tools and sandbox
None.

## 7. Calibration
Dev only: self-merge IoU 0.7 (the IoU chosen for detector fusion, LOG 2026-10-31). Dev 17.87 with
Mistral's names (GLM 5.3 names 17.97, Claude Opus 5.5 names 19.38; Mistral's kept because they
fuse better in `five`, LOG 2026-11-02 evening). The expansion prompt was written once, not tuned.

## 8. Evaluation data
dev (472 images), full test (14,446 images), mt2 / mt5 / mt10 subsets. No failure.

## 9. Performance
| Eval set | mAP | AP50 | Aerial | Document | Flora/Fauna | Industrial | Lab Imaging | Misc | Sport | results JSON |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| full_test | 18.70 | 31.81 | 23.3 | 15.5 | 30.0 | 13.4 | 3.5 | 20.5 | 20.0 | results/zs_sam3_mx_all_test.json |
| mt10 | 22.40 | 36.26 | 30.2 | 18.3 | 34.9 | 16.3 | 3.8 | 24.8 | 23.8 | results/zs_sam3_mx_mt10_all_test.json |
| mt5 | 24.56 | 39.13 | 31.2 | 20.5 | 39.2 | 18.7 | 5.7 | 25.0 | 24.0 | results/zs_sam3_mx_mt5_all_test.json |
| mt2 | 28.51 | 45.36 | 33.7 | 24.6 | 42.0 | 23.2 | 8.3 | 31.6 | 29.3 | results/zs_sam3_mx_mt2_all_test.json |
| dev | 17.87 | 22.48 | 19.9 | 2.2 | 58.1 | 9.0 | 0.0 | – | – | results/zs_sam3_mx_dev_valid.json |

Same images: SAM 3 with raw names 15.37 full test / 20.19 mt5; `eff3` 20.07 / 26.62.

## 10. Distribution over the 100 datasets
**zs_sam3_mx_all_test** (n = 100, mean 18.70)

| min | p10 | p25 | median | p75 | p90 | max | # < 0.01 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.0 | 0.3 | 4.0 | 13.5 | 29.2 | 40.7 | 76.3 | 3 |

- best 5: penguin-finder-seg 76.3, dataconvert 67.9, tomatoes-2 65.5, signatures 64.3, thermal-cheetah 60.0
- worst 5: canalstenosis 0.0, ufba-425 0.0, deeppcb 0.0, x-ray-id 0.0, cable-damage 0.0

**zs_sam3_all_test** (n = 100, mean 15.37)

| min | p10 | p25 | median | p75 | p90 | max | # < 0.01 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.0 | 0.0 | 2.5 | 7.6 | 23.8 | 38.2 | 75.4 | 8 |

- best 5: penguin-finder-seg 75.4, tomatoes-2 72.3, signatures 60.2, dataconvert 57.7, trail-camera 54.7
- worst 5: circuit-voltages 0.0, grass-weeds 0.0, peixos-fish 0.0, cable-damage 0.0, canalstenosis 0.0


zs_sam3_mx_all_test - zs_sam3_all_test on 100 datasets: zs_sam3_mx_all_test better on 78, worse on 15 (|diff| > 0.05)
**diff zs_sam3_mx_all_test - zs_sam3_all_test** (n = 100, mean 3.33)

| min | p10 | p25 | median | p75 | p90 | max |
|---:|---:|---:|---:|---:|---:|---:|
| -10.1 | -0.5 | 0.1 | 1.1 | 5.2 | 11.2 | 30.6 |

- best 5: thermal-cheetah 30.6, pig-detection 27.3, wb-prova 22.1, ball 19.1, peixos-fish 18.2
- worst 5: truck-movement -10.1, tomatoes-2 -6.8, aquarium-combined -6.3, roboflow-trained-dataset -5.6, crystal-clean-brain-tumors-mri-dataset -4.8

Produced by `python scripts/sota/dataset_distribution.py results/zs_sam3_mx_all_test.json results/zs_sam3_all_test.json --markdown` (per-dataset values in the results JSON).

## 11. Cost
**0.152 GPU-s/image** on one B200 (inference only, batch 1; 2,192 GPU-s for the 14,446 test images;
`scripts/sota/efficiency.py`), i.e. 1.5× plain SAM 3 for 3–4× more prompts (the vision features
are computed once per image). Name expansion: one Mistral Large 4 call per dataset (100 calls,
≈ $1.5 in total). Self-WBF on CPU.

## 12. Failure modes and reading
- +3.3 mAP over SAM 3 with raw names (78 datasets up, 15 down), at 1.5x its cost: the cheapest
  single-model gain found. Largest gains where the raw name is jargon or non-English
  (thermal-cheetah +30.6, pig-detection +27.3, wb-prova +22.1, peixos-fish +18.2).
- Losses where the raw name was already the right prompt and the alternatives add false positives
  (truck-movement −10.1, tomatoes-2 −6.8, aquarium-combined −6.3).
- Code-like names stay at 0 (canalstenosis, ufba-425, deeppcb, x-ray-id): the LLM cannot guess
  the concept from a code, and can mislead (ufba-425 "26" → a road sign).
- Under the ~0.2 GPU-s/image line it is the best full-test pipeline measured so far (18.70 at
  0.152), see `efficiency.md`.
