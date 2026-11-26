# What limits zero-shot RF100-VL? (workstream D, 2026-11-19)

Analysis by workstream D (CPU only, no model calls), written up by the manager from
`summary.json` and D's report. Scripts: `scripts/sota/analysis/`; outputs in this folder
(`summary.json`, `per_dataset.json`, `classes.json`, `datasets.json`, `minitest.json`, plots).
All numbers are on the RF100-VL **test** split (100 datasets, official protocol, maxDets 500),
except the mini-test section. The numpy re-implementation of the scoring used here matches
`scripts/sota/evaluate.py` on every dataset (largest difference 3.5e-6; `validate.json`).

## Findings

1. **Not saturated.** Zero-shot `five` = 21.56 mAP, our 10-shot pipeline 40.97, fully supervised
   about 60 (literature). With `five`, 38 datasets score below 10 mAP (24 below 5, 9 below 1);
   with 10 shots the worst dataset scores 7.4.
2. **Scoring/ranking is the largest limit: about +23.5 mAP at stake.** Re-scoring `five`'s own
   boxes with an oracle (true positives 1, false positives 0, boxes unchanged) gives **45.0**,
   above our 10-shot pipeline. The correct boxes exist but are buried: about 39 background false
   positives per ground-truth box. The 122B verifier gained about +4 on dev, roughly 1/6 of this
   headroom. (This oracle also deletes every false positive, so it is a loose upper bound for any
   verifier or re-ranker.)
3. **Box extent / annotation conventions: about +13.5 mAP now, +38.6 once scoring is fixed.**
   `five`'s AP50 is 35.1 against mAP 21.6. Snapping matched boxes to the ground truth gives 35.0;
   with perfect scores too, it gives 83.7 instead of 45.0. In 19 datasets the top boxes are more
   than twice the ground-truth size: whole car instead of the logo, bee instead of the mite,
   field instead of the pylon. Those datasets average 9.3 mAP against 24.4 for the rest.
4. **Naming: +6.7 mAP for `five`, +10.1 for SAM 3 alone** (oracle re-labelling of matched boxes).
   It explains most near-zero datasets. Class AP of `five` by name type:
   - numeric / code names (tooth numbers, `L1-L2`, digits; 47 classes): **0.2**;
   - word + number: 10.9;
   - fine-grained sibling names (`Ally Knight` / `Enemy Knight`; 127 classes): 9.7;
   - other word names (309 classes): 19.9.
   
   After 10-shot fine-tuning these become 26.3 / 32.5 / 40.6 / 38.4.
5. **Missing boxes: about 11 points of recall.** The union of the five raw zero-shot sources covers
   86% of the ground-truth boxes at IoU 0.5 class-agnostic (79% with the right class), with the
   top 100 boxes per image. `five` at top 500: 88% class-agnostic, 83% class-aware. Recall is
   lowest in Lab Imaging (50% class-aware) and Document (68%).
6. **Per-dataset mAP tracks recall, not object size.** Spearman correlation with `five` mAP:
   same-class recall of the zero-shot union +0.74, number of classes −0.34, top-box/GT size
   ratio −0.31, objects per image +0.06, median relative object size +0.03.
7. **Where the few-shot gain comes from depends on how many boxes we count.**
   - With the top 100 boxes per image, 77 datasets already have their boxes found and named
     (class-aware recall ≥ 70%). They carry 72% of the zero-shot → 10-shot gain, mostly from
     conventions and ranking rather than new concepts.
   - With the top 10 boxes per image, which is closer to what drives AP, the split is 25% /
     24% / 50% between found-and-named / found-but-misnamed / not found.
   
   Either way, a large part of the gain is ranking and conventions, which a better zero-shot
   scorer could in principle recover. Truly novel visual concepts (mostly medical and PCB) are a
   minority.
8. **By domain (`five` mAP → 10-shot mAP, class-aware union recall):**

   | Domain | `five` mAP | 10-shot mAP | Class-aware recall |
   |---|---:|---:|---:|
   | Lab Imaging | 4.4 | 25.5 | 50% |
   | Industrial | 14.9 | 44.1 | 78% |
   | Document | 18.5 | 37.7 | 68% |
   | Sport | 21.8 | 41.6 | 94% |
   | Misc | 22.5 | 43.5 | 83% |
   | Aerial | 27.9 | 42.3 | 92% |
   | Flora/Fauna | 35.1 | 45.7 | 89% |

**Implication for the pipelines.** The highest-value lever is a better scorer or verifier of the
existing proposals: this is where an MLLM or agent can help, by judging candidate boxes rather
than producing boxes from scratch. Next comes box-extent conventions (which part of the object
the dataset boxes), then naming (code-like names are hopeless without instructions or examples),
and only then raw recall.

## Oracle table (test mAP)

`label`: matched boxes take the class of their best ground truth. `box`: matched boxes snapped
to the ground truth (IoU ≥ 0.5; `box03`: IoU ≥ 0.3). `score`: true positives scored 1, false
positives 0. Shapley values split the `all` gain into label (L), box (B) and score (S) parts.

| Pipeline | base | label | box | score | label+box | box+score | all | Shapley L / B / S |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| SAM 3 | 15.4 | 25.4 | 26.3 | 30.9 | 44.2 | 57.6 | 74.0 | 13.1 / 23.0 / 22.5 |
| MM-GDINO-L | 15.9 | 24.6 | 25.2 | 39.6 | 39.3 | 71.5 | 79.6 | 8.7 / 22.8 / 32.3 |
| eff3 | 20.1 | 27.6 | 33.6 | 42.4 | 45.3 | 80.6 | 87.7 | 7.3 / 28.0 / 32.3 |
| **five** | **21.6** | 28.3 | 35.0 | **45.0** | 45.1 | 83.7 | 89.1 | 6.1 / 27.7 / 33.7 |
| ft MM-GDINO-L (10-shot) | 34.5 | 38.5 | 53.8 | 48.7 | 59.9 | 79.4 | 82.2 | 3.6 / 25.7 / 18.4 |
| fs_bl_five (10-shot top) | 41.0 | 44.9 | 62.7 | 57.0 | 67.9 | 94.3 | 95.6 | 2.7 / 29.9 / 22.0 |

Plot: `oracles.png`.

## Recall (test, % of ground-truth boxes found at IoU 0.5, top-K boxes per image)

| Source | agnostic K10 | class K10 | agnostic K100 | class K100 | agnostic K500 | class K500 |
|---|---:|---:|---:|---:|---:|---:|
| SAM 3 | 47.2 | 33.5 | 69.1 | 50.2 | 73.3 | 56.4 |
| MM-GDINO-L | 46.2 | 34.5 | 73.1 | 61.5 | 78.9 | 71.1 |
| SAM 3 + expanded names | 45.7 | 36.2 | 74.5 | 61.7 | 83.1 | 73.4 |
| `five` | 51.2 | 42.2 | 79.7 | 71.4 | 88.5 | 83.2 |
| union of raw zero-shot sources | 64.6 | 52.9 | 86.2 | 78.9 | 90.8 | 86.2 |
| fs_bl_five (10-shot) | 65.6 | 62.3 | 89.7 | 87.3 | 95.0 | 93.4 |

At IoU 0.75, `five`'s class-aware recall drops to 30 / 49 / 58 (K10 / K100 / K500), the box-extent
problem again. Plots: `recall.png`, `recall_vs_map.png`.

## Error decomposition (TIDE-style)

`summary.json` → `tide` holds the per-error ΔAP50 per pipeline and domain, plus the counts per
ground-truth box. For SAM 3 the largest fixable error is classification: ΔAP50 16.1 overall,
21.5 on Documents. Localisation dominates on Aerial (13.6). Background false positives cost about
4.7, and 17 background boxes are emitted per ground-truth box. Plot: `tide.png`.

## Distribution over the 100 datasets

| Pipeline | min | p10 | p25 | median | p75 | p90 | max | < 1 | < 5 | < 10 | share of mean from top 20 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SAM 3 | 0.0 | 0.0 | 2.5 | 7.6 | 23.8 | 38.2 | 75.4 | 19 | 38 | 53 | 57% |
| MM-GDINO-L | 0.0 | 0.4 | 2.6 | 10.6 | 24.9 | 39.5 | 73.4 | 18 | 40 | 49 | 56% |
| `five` | 0.0 | 1.2 | 5.4 | 17.1 | 32.1 | 49.6 | 77.8 | 9 | 24 | 38 | 49% |
| fs_bl_five (10-shot) | 7.4 | 20.4 | 28.6 | 39.8 | 51.6 | 60.6 | 87.7 | 0 | 0 | 3 | 32% |

Plots: `dist.png`, `covariates.png`, `name_types.png`, and the worst datasets' images and class
lists in `worst_1.png`, `worst_2.png`.

## Mini-test validity (for comparing expensive pipelines)

Over 1,000 random redraws of the lists, the mini-test ranks the existing full-test zero-shot
pipelines the same way as the full test (Spearman 0.98).

| List | Images | 95% band of a paired difference | SD of one pipeline's mean |
|---|---:|---|---:|
| mt2 | 200 | ±2.0 mAP | 1.40 |
| mt5 | 500 | ±1.3 mAP | 0.86 |
| mt10 | 1000 | ±0.9 mAP | 0.57 |

The mini-test inflates mAP by an amount that depends on the pipeline: +4.7 to +7.5 on mt5, +8.6
to +12.7 on mt2. For example, SAM 3 minus MM-GDINO-L is −0.5 on the full test but −2.6 on mt5.
This inflation is not captured by the bands above, so **treat differences under 2 mAP on mt5,
or under 3 on mt2, as inconclusive**. Be especially careful between a few-box MLLM and a dense
detector. New pipelines can be added with `scripts/sota/analysis/score_minitest.sh name:dir`.
Plot: `minitest.png`; per-pipeline JSONs: `minitest_results/`.

## Methods (short)

- Matching: greedy by score at IoU 0.5 (COCO-style), per image, maxDets 500.
- Oracles: applied to each pipeline's own boxes, then scored with the official protocol.
- Name types: heuristic classification of class names (numeric/code, abbreviation,
  word+number, words, with a sibling flag when classes in a dataset share a head noun), plus
  manual inspection of the worst datasets.
- Size mismatch: median linear size of the top-10 boxes per image > 2× the median ground-truth
  size.
- Choices and open questions: `question.txt` Q-D1.
