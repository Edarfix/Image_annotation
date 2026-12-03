# Running your own dataset as an RF100-VL task: what `five` is, what scores to expect

Status 2026-12-03. Numbers are read from `results/metrics/*.json` (file named in each table).
Part 1 is for people. Part 2 is a brief to paste into an LLM coding agent that prepares the dataset
and runs the pipeline.

---

## Part 1, for the human reader

### 1.1 The benchmark in five lines

**RF100-VL** (Robicheaux et al., NeurIPS 2025 D&B, [arXiv 2505.20612](https://arxiv.org/abs/2505.20612)):
100 object-detection datasets from Roboflow Universe in 7 domains (aerial, documents, flora/fauna,
industrial, lab imaging, sport, misc). The model gets the images and the **class names** (zero-shot), or the
class names plus about **10 labelled boxes per class** (10-shot). Each dataset is scored on its own
and the benchmark number is the mean over the 100 datasets.

A typical dataset (median over the 100, with the range in brackets):

| | median | range |
|---|---:|---|
| test images | 102 | 12 – 500 (14,446 in total) |
| classes | 4 | 1 – 34 |
| boxes per test image | 4.7 | 1 – 75 |
| 10-shot train images | 30.5 | 4 – 272 (about 10 boxes per class) |

### 1.2 How a score is computed (and what a false positive costs)

The protocol is the official one: pycocotools `COCOeval` on boxes, **mAP@[.50:.95]** with **maxDets
= 500**, each dataset separately, then the mean over datasets (`src/ovannot/eval/detection.py`).

For one dataset:

1. A prediction is a box, a class and a confidence score. For each class, all predictions on all
   test images are sorted by score, highest first.
2. Matching goes down that list. A prediction is a **true positive** if its IoU with a
   ground-truth box of the same class that is not yet matched is above a threshold t; it takes the best
   such box. Otherwise it is a **false positive**: a box on nothing, a box of the wrong
   class, a box that is too loose, or a **second box on an object already matched** (duplicate).
3. Walking down the sorted list gives a precision–recall curve. AP is the mean of the
   interpolated precision at 101 recall levels. COCO averages it over 10 thresholds t = 0.50,
   0.55 … 0.95 (mAP; AP50 uses t = 0.5 only), then over the classes that have ground truth.

What this means in practice:

- **A false positive only costs something if it outranks true positives.** Interpolated precision at
  recall r is the best precision reached at any recall ≥ r. Wrong boxes scored below the last
  correct one therefore change nothing. Many low-confidence boxes are cheap, and
  the **ranking of the scores matters as much as the boxes**. This is why the pipelines keep every
  box above score 0.01, up to 500 per image.
- **Duplicates are false positives.** That is why outputs of several models are merged by box fusion
  (WBF) rather than concatenated.
- **An unlabelled real object counts as a false positive.** The test images must be labelled
  **exhaustively**: every instance of every class. A partially labelled test set punishes the
  better detector.
- **Tight boxes matter.** mAP averages the thresholds up to 0.95, so a box that finds the object but
  is loose scores well in AP50 and poorly in mAP.
- Every class weighs the same within a dataset (a rare class counts as much as a common one), and every
  dataset weighs the same in the benchmark mean. Classes without ground truth in the test set are
  left out, so predictions for them cost nothing.

### 1.3 What `five` is

`five` is the **fusion of five zero-shot detector runs**. No training, no per-dataset tuning, open
models only, **0.84 GPU-s per image** on one B200 (about 1.5 GPU-minutes for a 100-image test set).

```
image + class names
 ├─ SAM 3                   one text prompt per class name ─────────────┐
 ├─ MM-Grounding-DINO-L     all names in one caption "a. b. c." ────────┤
 ├─ MM-Grounding-DINO-B     same, base model ───────────────────────────┼─► WBF per class ─► boxes + scores
 ├─ SAM 3       + phrases   each name + up to 3 LLM-written phrases ────┤   (IoU 0.7, equal weights,
 └─ MM-GDINO-L  + phrases   same phrases, merged per class first ───────┘    ≤ 500 boxes per image)
```

- **Weighted box fusion (WBF)** clusters boxes of the same class with IoU above 0.7 across the runs.
  It averages their coordinates, weighted by score, and gives the cluster a score that grows with the
  number of runs that found it. Objects found by several models move up the ranking, isolated
  boxes move down. The settings (IoU, weights) were fixed on 5 development datasets, then frozen.
- **Phrases:** an LLM (Mistral Large 4, one call per dataset) reads the list of class names only
  (no image, no dataset name) and writes up to 3 short visual phrases per class, e.g.
  `Antlerless` → "deer without antlers", "female deer". This helps when names are codes, jargon or
  abbreviations. **Setting caveat (owner decision, 2026-12-02):** because two of the five runs use
  LLM-rewritten names, `five` and everything built on it belong to the setting
  **`zero_shot_llm_names`**, not to strict zero-shot (image + verbatim names). Published baselines
  use verbatim names. A strict zero-shot fusion without the two phrase runs is being measured now
  (see "What remains").
- Code: `pipelines/p10_fusion/` (`sources.yaml` = the runs, `variants.yaml` = `five` and every
  other fusion), `src/ovannot/rf100vl/{propose,fusion,evaluate}.py`.

### 1.4 Main results (RF100-VL full test, 100 datasets, mean mAP)

| Pipeline | Setting | mAP | AP50 | Results file |
|---|---|---:|---:|---|
| SAM 3 alone, verbatim names (our run; published 15.2) | zero-shot | 15.37 | 26.34 | `zs_sam3_all_test.json` |
| MM-GDINO-L alone, verbatim names (our run; published 15.7¹) | zero-shot | 15.86 | 25.19 | `zs_mmgdino_l_all_test.json` |
| **`five`** (5 detector runs, WBF) | zero-shot + LLM names | **21.56** | 35.05 | `zs_five_all_test.json` |
| `five` re-scored by a local MLLM judge (Qwen3.5-122B) + its boxes (`top_q122`, open models only) | zero-shot + LLM names | 25.08 | 40.85 | `zs_top_q122_mllm_q122_all_test.json` |
| Best zero-shot (`top_tight`: judged `five` + boxes of 3 MLLMs tightened by SAM 3; images sent to the Mistral API) | zero-shot + LLM names | 28.21 | 46.60 | `zs_five_q122_4way_tight_all_test.json` |
| MM-GDINO-L fine-tuned per dataset on the 10 shots (`ft_l`) | 10-shot | 34.52 | 53.80 | `fs_ft_l_v2_all_test.json` |
| **10-shot top** (`fs_top`: fine-tuned MM-GDINO-B + -L + `five`, WBF 2:2:1) | 10-shot | **40.97** | 62.72 | `fs_bl_five_all_test.json` |
| Best published 10-shot (FT-FSOD, [arXiv 2603.28182](https://arxiv.org/abs/2603.28182)) | 10-shot | 41.9 | | paper, Tab. 3 |

¹ The sources name this baseline differently (MM-Grounding-DINO-L, GroundingDINO, gDino-T);
being checked.

**One dataset is not the benchmark mean.** The spread across datasets is very large:

| Pipeline | min | 25 % | median | 75 % | max |
|---|---:|---:|---:|---:|---:|
| SAM 3 alone | 0.0 | 2.4 | 7.6 | 23.5 | 75.4 |
| `five` | 0.0 | 5.1 | 17.1 | 32.0 | 77.8 |
| `top_tight` | 0.0 | 14.8 | 24.3 | 39.4 | 78.0 |
| `fs_top` (10-shot) | 7.4 | 27.6 | 39.5 | 51.6 | 87.7 |

Per domain (mean mAP), the closest reference for a new dataset of the same kind:

| Domain | `five` | `fs_top` |
|---|---:|---:|
| Aerial | 27.9 | 42.3 |
| Document | 18.5 | 37.7 |
| Flora/Fauna | 35.1 | 45.7 |
| Industrial | 14.9 | 44.1 |
| Lab Imaging | 4.4 | 25.5 |
| Misc | 22.5 | 43.5 |
| Sport | 21.8 | 41.6 |

### 1.5 What makes your dataset comparable to one RF100-VL dataset

1. **Same format and splits:** COCO detection JSON with axis-aligned boxes, and `train` / `valid` / `test`
   (exact layout in Part 2).
2. **An exhaustively labelled test set** of roughly RF100-VL size (about 100 images; a few dozen is
   already noisy). The test images are never used for any choice.
3. **Class names as your annotators use them**, verbatim and unique, with no description added. They are the
   only text input of the zero-shot setting. The dataset name is never given to a model.
4. **10-shot setting (optional):** a `train` split of fully labelled images with about 10 boxes per
   class, plus a `valid` split of the same kind (used only to pick the fine-tuning checkpoint).
5. **No per-dataset tuning** in zero-shot: no prompt, threshold or weight chosen by looking at
   this dataset's results. Run the frozen pipelines as they are.
6. **Report the setting with the number** (zero-shot verbatim / zero-shot + LLM names / 10-shot).
   Read it against the distribution and the domain means above, and preferably
   **run several pipelines** (SAM 3 alone, `five`, `fs_top` if you have 10 shots): the gaps between
   them are more comparable across datasets than one absolute number.
7. **Confidential data:** only local models. `five`'s five runs are local, but the phrase step calls
   the Mistral API: for a proprietary dataset, write the phrases with a local LLM (served on the
   cluster), or drop the two phrase runs. Never paste the class names into an external chat. Keep
   everything about it (data, predictions, scores) in folders whose name ends with `_private`
   (git-ignored).

### 1.6 Work in progress (not citable yet)

- **Agents:** an MLLM that calls SAM 3, zooms and submits boxes (`pipelines/p30_agent/`). On the
  5 development datasets (prompt v4, one iteration on these datasets, sparse labels), Claude Opus 5.5 and
  GPT-6.2-astra agents score about 60–64 mAP, against 36 for `five` and 67 for `fs_top`. This is not a test
  result. Test runs (10 test datasets) were interrupted and will be redone.
- **10-shot pipeline builder:** a Claude Code agent that builds a per-dataset pipeline from the 10
  shots in a sandbox. The pilot on the development datasets is running.
- **Simplification of the standard pipeline** (YOLOE added, which parts are needed): ablations running.

---

## Part 2, brief for an LLM coding agent

Copy everything below into the agent. Replace `<name>` (lowercase, dashes, unique) and `<src>`
(where the raw dataset is).

```text
GOAL
Prepare one object-detection dataset as an RF100-VL-style task in the repository ovannot
(Image_annotation), run the frozen zero-shot pipeline `five` on its test split, and report the
official-protocol mAP. Do not tune anything on this dataset.

HARD RULES
- If the dataset is proprietary: no external API (no Mistral, Claude, GPT, web upload) may see
  its images, class names or results. All its files live under paths whose name ends in
  `_private` (git-ignored). Never write its name, classes or numbers into a tracked file
  (results/metrics, configs, README, commit messages).
- Never put the dataset name or any description in a model prompt: class names only.
- Do not edit src/ovannot/eval/ (frozen evaluation) or any stored results file.
- GPU work runs through SLURM (always pass --time); CPU work on the login node after
  `source scripts/env.sh`. Read AGENTS.md and ../AGENTS.md first.

STEP 1 - LAYOUT
  $OVANNOT_DATA/rf100vl/<name>/{train,valid,test}/_annotations.coco.json
  $OVANNOT_DATA/rf100vl/<name>/{train,valid,test}/images/<file_name>
For a proprietary dataset use OVANNOT_DATA=$PWD/data/<name>_private and
OVANNOT_RF100VL_CACHE=$PWD/cache/<name>_private/rf100vl (export both in every shell and job).
Zero-shot only needs `test` (create empty train/valid JSONs with the same categories if the
splits do not exist). 10-shot needs `train` (fully labelled images, about 10 boxes per class)
and `valid`.

STEP 2 - COCO SCHEMA (each split)
- categories: [{"id": 0..K-1, "name": <verbatim class name>}], identical list in the 3 splits,
  names unique. The label index used everywhere = position in the list sorted by id.
- images: [{"id": int unique, "file_name": str, "width": int, "height": int}], width/height of
  the image AFTER applying its EXIF orientation.
- annotations: [{"id": int unique and >= 1, "image_id", "category_id", "bbox": [x, y, w, h]
  (absolute pixels, top-left origin, in the EXIF-transposed image), "area": w*h,
  "iscrowd": 0}].  Annotation ids must start at 1: pycocotools treats a match with id 0 as
  unmatched, so an id of 0 silently turns a true positive into a false positive.
- Test images: every instance of every class labelled (unlabelled objects count as false
  positives). Drop images that cannot be labelled exhaustively.

STEP 3 - VALIDATE (must print no assertion error)
python - <<'PY' "$OVANNOT_DATA/rf100vl/<name>"
import json, sys
from collections import Counter
from pathlib import Path
from PIL import Image, ImageOps
root, ref = Path(sys.argv[1]), None
for split in ("train", "valid", "test"):
    coco = json.loads((root / split / "_annotations.coco.json").read_text())
    cats = sorted((c["id"], c["name"]) for c in coco["categories"])
    assert [i for i, _ in cats] == list(range(len(cats))), "category ids must be 0..K-1"
    assert len({n for _, n in cats}) == len(cats), "class names must be unique"
    assert ref in (None, cats), "same categories in every split"
    ref = cats
    ims = {im["id"]: im for im in coco["images"]}
    assert len(ims) == len(coco["images"]), "duplicate image ids"
    for im in ims.values():
        with Image.open(root / split / "images" / im["file_name"]) as f:
            assert ImageOps.exif_transpose(f).size == (im["width"], im["height"]), im
    ids = [a["id"] for a in coco["annotations"]]
    assert len(set(ids)) == len(ids) and min(ids, default=1) >= 1, "annotation ids unique, >= 1"
    for a in coco["annotations"]:
        im, (x, y, w, h) = ims[a["image_id"]], a["bbox"]
        assert w > 0 and h > 0 and x >= 0 and y >= 0, a
        assert x + w <= im["width"] + 1 and y + h <= im["height"] + 1, a
        assert a["category_id"] in dict(cats) and a.get("iscrowd", 0) == 0 and "area" in a, a
    n = Counter(a["category_id"] for a in coco["annotations"])
    print(split, len(ims), "images", len(ids), "boxes", {name: n.get(i, 0) for i, name in cats})
PY

STEP 4 - THE FIVE DETECTOR RUNS (GPU, about 0.84 GPU-s per image in total)
Prediction cache: one JSON line per image in $OVANNOT_RF100VL_CACHE/<dir>/<name>/<split>.jsonl
(default cache/rf100vl/...). Set SOTA_OUT to "$OVANNOT_RF100VL_CACHE/proposals" if you changed
the cache. 1 GPU and 30 minutes are enough for a few hundred images.
  P=$PWD/../.envs/Image_annotation__arm-container-tf457/bin/python  # MM-GDINO needs transformers 4.57.6
  sbatch --gres=gpu:1 --time=00:30:00 scripts/slurm/propose.sbatch sam3 <name> --splits test
  SOTA_PY=$P sbatch --gres=gpu:1 --time=00:30:00 scripts/slurm/propose.sbatch mmgdino_l <name> --splits test
  SOTA_PY=$P sbatch --gres=gpu:1 --time=00:30:00 scripts/slurm/propose.sbatch mmgdino_b <name> --splits test
Phrase runs (setting zero_shot_llm_names). Names file = JSON
  {"<name>": [["<class 0 verbatim>", "phrase", "phrase", "phrase"], ["<class 1>", ...], ...]}
  (one row per class in label order; first element = the verbatim name; at most 3 phrases of
  2-6 words describing what the object looks like; written from the class names alone).
  Public dataset: `python -m ovannot.rf100vl.names --model mistral-large-4 --datasets <name>`
  writes it into configs/rf100vl/names/mistral-large-4.json, with the prompt of names.py.
  Proprietary dataset: produce the same JSON with a LOCAL model and the same prompt (PROMPT in
  src/ovannot/rf100vl/names.py), save it as data/<name>_private/names.json, never hand-tune it.
  sbatch --gres=gpu:1 --time=00:30:00 scripts/slurm/propose.sbatch sam3 <name> --splits test --names-file <names.json> --tag mx
  SOTA_PY=$P sbatch --gres=gpu:1 --time=00:30:00 scripts/slurm/propose.sbatch mmgdino_l <name> --splits test --names-file <names.json> --tag mx
Check that the 5 folders proposals/{sam3,mmgdino_l,mmgdino_b,sam3_mx,mmgdino_l_mx}/<name>/
hold test.jsonl with one line per test image.

STEP 5 - FUSE AND SCORE (CPU, seconds)
  source scripts/env.sh
  python -m ovannot.rf100vl.recipe p10_fusion:five --split test --group <name> --work <workdir>
<workdir> = a *_private folder for proprietary data. Never pass --store or --write (they write into
results/metrics). The line "evaluate five: mAP .. AP50 .." is the result. Ignore the
"stored ..., delta" comparison (it is the 100-dataset mean) and the mt5 line (RF100-VL only).
Check run of the procedure: `--group into-the-vale` must print mAP 50.86 (2026-12-03).
Other frozen variants run the same way where their sources exist, e.g. p10_fusion:sam3 (SAM 3 alone).
Without the phrase runs: fuse the three verbatim runs (strict zero-shot):
  python -m ovannot.rf100vl.fusion --src proposals/sam3:1 --src proposals/mmgdino_l:1 \
    --src proposals/mmgdino_b:1 --iou 0.7 --split test --group <name> --out <workdir>/three
  python -m ovannot.rf100vl.evaluate --pred <workdir>/three --split test --group <name> \
    --name three --out <workdir>

STEP 6 - REPORT
Give: dataset size (test images, classes, boxes per image), setting, mAP and AP50 of each
pipeline run, and where they fall against the RF100-VL distribution and the domain mean of
docs/rf100vl_task_handout.md (Part 1.4). Say which pipelines were not run and why.

10-SHOT (fs_top), only if asked: per-dataset fine-tuning of MM-GDINO-B and -L
(pipelines/p20_finetune, scripts/slurm/finetune.sbatch, checkpoint chosen on `valid`), then
p10_fusion:fs_top. The exact v2 hyper-parameters are marked TODO(verify) in
pipelines/p20_finetune/recipe.yaml: ask the repository owner before running it.
```
