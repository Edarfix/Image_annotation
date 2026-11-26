# Detectors and detector fusions: SAM 3, MM-GDINO, `sam3_mx`, `eff3`, `five`

Notebook with images: [`../notebooks/01_detectors_fusions.ipynb`](../notebooks/01_detectors_fusions.ipynb).
Detailed pipeline cards: [`../../pipeline_cards/`](../../pipeline_cards/) (`sam3.md`,
`mmgdino_l.md`, `mmgdino_b.md`, `sam3_mx.md`, `eff3.md`, `five.md`). Numbers are taken from
`report/REPORT_FULL.md` §3.1–3.4 and the results JSONs named below.

## 1. How it works

| Pipeline | What it is | Script |
|---|---|---|
| SAM 3 | `facebook/sam3` (rev `3c879f39…`). One text query per class name, verbatim. Each box takes its query's class. No threshold; up to 500 boxes per image. | `scripts/sota/propose.py` via `propose.sbatch sam3` |
| MM-GDINO-L / -B | `openmmlab-community/mm_grounding_dino_large_all` (snapshot `0445d0a0…`) and the base model, under transformers 4.57.6. Caption `"name1. name2. ..."`. | `propose.py` |
| `sam3_mx` | Mistral Large 4 rewrites each class name into up to 3 visual noun phrases. It is called once per dataset and sees only the list of class names. SAM 3 is prompted with every phrase. Boxes keep their class and are merged by self-WBF (IoU 0.7). | `expand_names.py`, then `propose.py`, then `fuse.py` |
| `mmgdino_l_mx` | The same expanded phrases, as extra caption entries for MM-GDINO-L, then self-WBF. Used only inside `five`. | same |
| `eff3` | WBF of SAM 3, `sam3_mx` and MM-GDINO-B. | `fuse.py` |
| `five` | WBF of SAM 3, MM-GDINO-L, MM-GDINO-B, `sam3_mx` and `mmgdino_l_mx`. | `scripts/sota/zs_top.sh test all fuse` |

**WBF** (`scripts/sota/fuse.py`):

- IoU 0.7, equal weights.
- The fused box is the score-weighted mean.
- The fused score is the mean, over the sources, of each source's best score in the cluster. A
  box seen by only one source is therefore down-ranked.

## 2. Prompt (verbatim)

Name expansion (`scripts/sota/expand_names.py`, variable `PROMPT`):

- sent once per dataset, as the single user message to `mistral-large-4`;
- temperature 0, top_p 1;
- `{names}` = the raw class names as lines `- <name>`.

```text
You help an open-vocabulary object detector (it understands short English noun phrases such as "red car" or "person wearing a helmet"). Below are the category names of ONE object-detection dataset, exactly as its annotators wrote them. Names can be codes, abbreviations, other languages or jargon. For each category, write up to 3 short alternative noun phrases (2-6 words) that describe what the object LOOKS like, so that the detector can find it. Use the other names of the list as context to infer the domain. Keep categories distinguishable from each other. If a name is already a clear visual noun, give close synonyms. Do not invent categories.

Categories:
{names}

Answer with JSON only: {"<category name>": ["phrase", ...], ...} with every category exactly once, spelled exactly as given.
```

Output: `research/rf100vl_sota/name_expansions/mistral-large-4.json`, shaped
`{dataset: [[name, alt1, alt2, alt3], ...]}`.

Example: ufba-425 class `11` (an FDI tooth number) becomes "triangular warning sign with cross".
The LLM cannot know from the names alone that these are teeth. See the notebook §1.

## 3. Context per image, tools, sandbox

- **Detectors:** each one sees the image plus the class names (raw, or the expanded phrases).
- **Expansion LLM:** sees only the class-name list of one dataset. It sees no image, no dataset
  name and no labels.
- **Tools:** none. Nothing else is in context.

## 4. Calibration (dev = 472 valid images of the 5 dev datasets)

| Choice | Values tried (dev mAP) | Kept |
|---|---|---|
| WBF IoU (2 sources) | 0.55 / 0.7 / 0.8 → 17.19 / **17.87** / 17.78 | 0.7 |
| WBF weights | equal beats 2:1 and 1:2 | equal |
| Source set | 3 raw sources 18.47; `three_mx` 20.32; `five` **20.35** | `five` |
| Naming LLM | Mistral L4 (inside `five`) 20.35; GLM 5.3 19.70; Claude Opus 5.5 19.96 | Mistral L4 |

Other dev references: SAM 3 16.22, MM-GDINO-L 14.72, `sam3_mx` 17.87, `eff3` 19.48
(`results/zs_*_dev_valid.json`, `fz_*_dev_valid.json`).

## 5. Evaluation data

- dev (tuning);
- the **full test** (100 datasets, 14,446 images);
- the mini-tests mt2 / mt5 / mt10, as references for the expensive pipelines.

## 6. Results

### Full test

| Pipeline | mAP | AP50 | Aerial | Doc | Flora | Indus. | Lab | Misc | Sport | GPU-s/img | JSON |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| SAM 3 | 15.37 | 26.34 | 22.1 | 11.6 | 24.3 | 10.7 | 2.9 | 18.0 | 12.8 | 0.101 | `zs_sam3_all_test` |
| MM-GDINO-L | 15.86 | 25.19 | 22.1 | 8.0 | 28.4 | 10.4 | 2.1 | 18.2 | 13.3 | 0.217 | `zs_mmgdino_l_all_test` |
| MM-GDINO-B | 13.51 | 21.51 | 19.6 | 7.7 | 24.0 | 7.9 | 1.7 | 15.6 | 12.7 | 0.126 | `zs_mmgdino_b_all_test` |
| `sam3_mx` | 18.70 | 31.81 | 23.3 | 15.5 | 30.0 | 13.4 | 3.5 | 20.5 | 20.0 | 0.152 | `zs_sam3_mx_all_test` |
| `eff3` | 20.07 | 33.56 | 25.9 | 18.3 | 32.3 | 14.0 | 4.0 | 21.3 | 19.7 | 0.379 | `zs_eff3_all_test` |
| **`five`** | **21.56** | 35.05 | 27.9 | 18.5 | 35.1 | 14.9 | 4.4 | 22.5 | 21.8 | 0.842 | `zs_five_all_test` |
| *published zero-shot best (MM-GDINO-L)* | *15.7* | | | | | | | | | | literature |

- `five` held-out (95 non-dev datasets): 21.66.
- `five` beats SAM 3 on 87 of the 100 datasets.

### Mini-test mt5 (500 images)

These numbers are the references for the MLLM and agent pipelines:

| SAM 3 | MM-GDINO-L | MM-GDINO-B | `sam3_mx` | `eff3` | `five` |
|---:|---:|---:|---:|---:|---:|
| 20.19 | 22.82 | 19.31 | 24.56 | 26.62 | 27.91 |

## 7. Distribution over the 100 datasets (full test)

Source: `report/dist_docs.json`, made with `scripts/sota/dist_report.py`.

| Pipeline | min | p10 | median | p90 | max | # datasets < 1 mAP |
|---|---:|---:|---:|---:|---:|---:|
| SAM 3 | 0.0 | 0.0 | 7.6 | 38.2 | 75.4 | 19 |
| MM-GDINO-L | 0.0 | 0.4 | 10.6 | 39.5 | 73.4 | 18 |
| MM-GDINO-B | 0.0 | 0.4 | 7.0 | 36.4 | 71.1 | 18 |
| `sam3_mx` | 0.0 | 0.3 | 13.5 | 40.7 | 76.3 | 11 |
| `eff3` | 0.0 | 1.0 | 15.5 | 47.9 | 76.4 | 10 |
| `five` | 0.0 | 1.2 | 17.1 | 49.6 | 77.8 | 9 |

- With `five`, 38 datasets score below 10 mAP and 24 below 5.
- The top 20 datasets carry 49% of the mean (`analysis/ANALYSIS.md`).

## 8. Failure modes

All of these are shown with images in notebooks 01 and 07.

1. **Ranking.**
   - `five` finds most boxes but buries them: about 39 background false positives per
     ground-truth box on the full test.
   - Re-scoring its own boxes with an oracle gives 45.0 mAP (+23.5).
2. **Box extent / annotation convention.**
   - The top boxes are 1.6× the ground-truth size on mt5.
   - In 19 datasets they are more than twice that size: whole car instead of the logo, bee
     instead of the mite, field instead of the pylon, whole dial instead of the digits
     (water-meter). Those datasets average 9.3 mAP.
3. **Naming.**
   - Code-like names (tooth numbers, `L1-L2`, mahjong tiles) score 0.2 class AP.
   - The boxes are often in the right place with the wrong class.
   - SAM 3 scores 0 on circuit-voltages, cable-damage, grass-weeds and varroa-mites.
4. **Recall.** It is lowest in Lab Imaging (50% same-class union recall) and Document (68%).
5. **Hopeless datasets** (medical, x-ray):
   - canalstenosis is 0 even with oracles;
   - xray, nih-xray, l10ul502, jellyfish and train are below 5 mAP on mt5.

## 9. Cost

- GPU-s per image (B200, batch 1, inference only): see the table above.
- Name expansion: about $1.5 once, for all 100 datasets.
- On the full-test Pareto front: SAM 3, `sam3_mx` and `eff3`. `five` is dominated by `eff3` +
  Qwen 9B boxes (REPORT_FULL §5).

## 10. Pending / to refresh

Workstream A recombines the winners on the full test, using these sources. New results will
appear in `../notebooks/01_detectors_fusions.ipynb` ("Pending" cell) after a rebuild.
