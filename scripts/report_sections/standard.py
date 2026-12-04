"""REPORT_FULL section: the standard pipeline (box sources -> WBF -> optional judge / tightening),
owned by workstream A1 (2026-12-02 round). ``cells()`` returns the notebook cells; the section
number is left to ``scripts/build_report.py`` (headings say "X.").

Every number shown by a code cell is read from ``results/metrics/`` (``ovannot.rf100vl.
viz_standard``); the numbers quoted in the text are those of the same files (listed next to them).
"""

from __future__ import annotations

from report_sections.cells import C, M

# Test images of varied domains, all in mt2 (so the mini-test sources have them too).
EXAMPLES = [
    ("zebrasatasturias", "test/16"),
    ("aquarium-combined", "test/61"),
    ("invoice-processing", "test/6"),
    ("dentalai", "test/121"),
    ("aircraft-turnaround-dataset", "test/6"),
    ("actions", "test/205"),
]
PANELS = ["SAM 3", "YOLOE", "ML4 v2", "zs best", "zs efficient", "llm-names best"]

HEAD = C("""
%matplotlib inline
from ovannot.rf100vl import viz, viz_standard as vs
viz.setup()
""")

INTRO = M("""
## X. The standard pipeline: box sources → weighted box fusion → optional judge — [`p10_fusion`](../configs/pipelines/p10_fusion/)

Every detection result of this report except the agents' comes from one pipeline: several models
("sources") each propose boxes for the dataset's class names, the boxes are merged by weighted box
fusion (WBF), and optionally an MLLM re-scores them (the judge) or SAM 3 tightens the MLLM boxes
first. This section takes the sources one by one (X.1), explains the fusion (X.2), measures what
each source and component adds with ablations run on dev and confirmed on the test (X.3), and shows
the chosen pipelines on test images of several domains (X.4).

**Two zero-shot settings** (owner's decision of 2026-12-02, AGENTS.md rule 5):
- `zero_shot`: the image and the **verbatim** class names, nothing else. This is the setting of the
  published zero-shot baselines (RF100-VL paper, SAM 3 paper, FT-FSOD: the detectors are prompted
  with the class names as written).
- `zero_shot_llm_names`: as above, plus phrases that an LLM (Mistral Large 4) wrote **from the class
  names alone** (no image, no dataset name). The sources `sam3_mx`, `mmgdino_l_mx` and the judge
  (its question quotes the phrases) use them, so every fusion containing them (`five`, `top`,
  `top_tight`, `all9`, ...) belongs to this setting.

The MLLMs used as detectors are prompted with the verbatim names (`ovannot.rf100vl.mllm` sends the
category names of the COCO file, as a JSON list in prompt v2), so they are `zero_shot` sources; SAM 3
tightening is a box prompt without text and does not change the setting.

For each setting the section ends with two pipelines: the **best** one and an **efficient** one (at
most 0.3 B200 GPU-seconds per image, no per-image API call). Older fusions that are no longer
needed are kept, reproducible, in
[`variants_archive.yaml`](../configs/pipelines/p10_fusion/variants_archive.yaml).
""")

# --------------------------------------------------------------------------------------- X.1
SOURCES = [
    M("""
### X.1 The box sources: detectors and MLLMs used as detectors

A source is the cached output of one model step: one JSON line per image with boxes (pixels),
labels and scores (`cache/rf100vl/<dir>/<dataset>/<split>.jsonl`), filled once on the GPU or
through an API and reused by every fusion. The table gives, for each source, what it is prompted
with, its cost per image and its score alone on dev (472 `valid` images of the 5 dev datasets,
sparse labels: §1 caveat) and on the full test. Each subsection below adds how the model is
called (the exact command) and what it does well or badly.
"""),
    C("vs.sources_overview()"),
    M("""
#### X.1.1 SAM 3 (`sam3`)

Meta's Segment Anything 3 (`facebook/sam3`), a promptable concept detector and segmenter. **Call:**
one text query per class, the verbatim class name; the image encoder runs once per image and its
features are shared by a batch of 16 queries; every box with score > 0.01 is kept (the score is the
box logit times SAM 3's "concept is present" probability), at most 500 per image
(`propose.py`, `Sam3Proposer`). Masks are never decoded. The best single detector on the verbatim
names; code-like names (`L1-L2`, tooth numbers) and annotator jargon score near 0.
"""),
    C('vs.source_card("sam3")'),
    M("""
#### X.1.2 MM-Grounding-DINO-L (`mmgdino_l`)

The OpenMMLab re-training of Grounding DINO (Swin-L, `openmmlab-community/mm_grounding_dino_large_all`,
apache-2.0; `configs/models/mmgdino_l.yaml`), the best published zero-shot model on RF100-VL.
**Call:** all class names in one caption `"name1. name2. ..."` (lower-cased, split in chunks under
the 256-token limit); a class's score is the mean sigmoid logit over its tokens; top 300 boxes per
chunk with score > 0.01. It must run under transformers 4.57.6 (5.13 shifts its boxes).
"""),
    C('vs.source_card("mmgdino_l")'),
    M("""
#### X.1.3 MM-Grounding-DINO-B (`mmgdino_b`)

The Swin-B version (`openmmlab-community/mm_grounding_dino_base_all`, identical weights to the
shared local copy; `configs/models/mmgdino_b.yaml`), called exactly as `mmgdino_l`; cheaper and
weaker.
"""),
    C('vs.source_card("mmgdino_b")'),
    M("""
#### X.1.4 YOLOE (`yoloe`, new in this round)

YOLOE ("Real-Time Seeing Anything", Tsinghua, arXiv 2503.07465; Ultralytics package): a YOLO
detector whose classifier is replaced by text embeddings (MobileCLIP text encoder, re-parameterised
into the head), trained on Objects365, GoldG and Flickr30k. Licence **AGPL-3.0** (code and weights;
`configs/models/yoloe_11l.yaml`). **Call:** `set_classes(<verbatim class names>)` (one text
embedding per class), the image at 640 px, end-to-end head (no NMS), every box with conf ≥ 0.001 (the
Ultralytics evaluation threshold), at most 500 per image (`propose.py`, `YoloeProposer`, venv
`scripts/setup/yoloe_env.sh`).

**Checkpoint chosen on dev** (alone, 472 images): YOLOE-26-X 6.03, YOLOE-26-L 7.18, **YOLOE-11-L
7.51**, YOLOE-v8-L 7.37, YOLOE-26-X at 1280 px 4.67 (`metrics/yoloe/*_dev_valid.json`). The newer
and larger YOLOE-26 models (better on LVIS) are not better here: RF100-VL's names and images are
far from the training vocabulary, and YOLOE's small text encoder gets little from code-like names.

**Full test** (YOLOE-11-L, frozen on dev): **7.84 mAP** (AP50 13.30,
`metrics/yoloe/yoloe_11l_all_test.json`) at **0.031 GPU-s per image** (one B200, model call incl.
pre/post-processing): the cheapest source of the project, and the weakest alone. In the fusions it
does not pass the test confirmation (X.3), except in the efficient `zero_shot` pipeline.
"""),
    C('vs.source_card("yoloe")'),
    M("""
#### X.1.5 Detectors with LLM-rewritten names (`sam3_mx`, `mmgdino_l_mx`; setting `zero_shot_llm_names`)

Mistral Large 4 rewrites the class names of each dataset once (one text call per dataset, the
list of names only: `ovannot.rf100vl.names`, prompt in §3.2), giving up to 3 descriptive phrases per
class. SAM 3 (or MM-GDINO-L) is then queried with the verbatim name **and** every phrase; the boxes
of a class are merged by a WBF of the source with itself (best phrase wins). The phrases help SAM 3
a lot and MM-GDINO-L not at all (full test 15.37 → 18.70 and 15.86 → 15.63).
"""),
    C('vs.source_card("sam3_mx")\nvs.source_card("mmgdino_l_mx")'),
    M("""
#### X.1.6 Qwen3.5-122B-A10B as a detector (`mllm_q122`)

An open MLLM (`configs/models/qwen3_5_122b.yaml`) served by vLLM (tensor parallel 2). **Call:** one
request per image (long side ≤ 1280 px): the image and prompt v1 ("Locate every instance that
belongs to the following categories: '<names>' ... JSON list of {bbox_2d, label, score}"), boxes in
Qwen's native 0-1000 relative coordinates, thinking off, greedy; the answer's boxes, labels and
self-reported confidences become the source (`ovannot.rf100vl.mllm`; the full request is shown in
§3.3). Its boxes are loose (AP50 far above mAP), which SAM 3 tightening corrects (X.3).
"""),
    C('vs.source_card("mllm_q122")'),
    M("""
#### X.1.7 Qwen3.5-9B as a detector (`mllm_q9`)

The small dense Qwen3.5 (`configs/models/qwen3_5_9b.yaml`), one GPU, same prompt and parsing as
`mllm_q122`. Cheap (0.12 GPU-s per image) and, alone, close to the 122B model on dev.
"""),
    C('vs.source_card("mllm_q9")'),
    M("""
#### X.1.8 Mistral Large 4 as a detector (`mllm_ml4`, paid API)

Through the Mistral API (images of public datasets only). Prompt v2 (class names as a JSON list),
boxes asked in 0-1000 relative coordinates (what the model answers anyway), reasoning effort low,
lenient label matching. About $0.0045 per image. The full-test run predates the owner's rule
restricting paid models to mini-tests; it is reused from the cache, never re-run.
"""),
    C('vs.source_card("mllm_ml4")'),
    M("""
#### X.1.9 GLM 5.3 flash as a detector (`mllm_glm`, paid API)

`zai-glm-5-3-flash` through the Mistral API, prompt v2, boxes in pixels (better than 0-1000 for
this model on dev), up to 16,384 output tokens. About $0.0012 per image; cached full-test run, as
`mllm_ml4`.
"""),
    C('vs.source_card("mllm_glm")'),
    M("""
#### X.1.10 Mini-test only: Claude Sonnet 5.5, GPT-5.6, Qwen3-VL-30B

Subscription models (and Qwen3-VL-30B, an earlier open baseline) were run on the 500-image
mini-test mt5 only (owner's rule for paid models). They are not part of the full-test pipelines;
their mt5 results are in §2.2 and §4.2.
"""),
    C("vs.sources_overview(['mllm_sonnet', 'mllm_gpt', 'mllm_q3vl30'])"),
    M("""
#### X.1.11 Two steps that act on boxes: SAM 3 tightening and the judge

- **SAM 3 tightening** (`<source>@tight`, `tighten.py` on GPU, `tighten_apply.py` on CPU): each of
  the top-150 boxes of an MLLM is given to SAM 3's interactive head as a box prompt; the new box is
  the mean of the old box and the mask's box (λ 0.5) and the score is multiplied by SAM's predicted
  mask IoU (β 1), both frozen on dev. 0.08 GPU-s per image and per source. No text: it does not
  change the setting.
- **The judge** (crop verifier, `verify.py` + `rescore.py`): Qwen3.5-122B sees a crop around each of
  the top-30 boxes of `five`, the box drawn in red, and is asked *Is the object inside the red
  rectangle a "{name}" ({LLM phrases})? Answer with yes or no*; P(yes) from the first-token
  log-probabilities; new score = s^0.75 · P(yes)^0.25, boxes beyond the top 30 get P = 0.05 (frozen
  on dev). 0.74 GPU-s per image. Because the question quotes the LLM phrases and the cached answers
  are for `five`'s boxes, the judge exists only in the `zero_shot_llm_names` setting.
"""),
]

# --------------------------------------------------------------------------------------- X.2
WBF = [
    M("""
### X.2 Weighted box fusion (WBF)

Several sources give several, slightly different boxes for the same object; kept as they are they
would be duplicates (false positives for AP). WBF (`ovannot.rf100vl.fusion.wbf`, after Solovyev et
al. 2021; CPU, cached boxes) merges them, **per image and per class** (boxes of different classes
are never merged):

1. Each box's score is multiplied by its source's weight; boxes are sorted by this score.
2. Going down the list, a box joins the existing cluster it overlaps most if that IoU is above 0.7
   (every fusion of this report); the cluster's box becomes the score-weighted mean of its members.
   Otherwise it starts a new cluster.
3. The fused score is Σ_s w_s · best_s / Σ_s w_s: each source's best weighted score in the
   cluster, summed, divided by the sum of **all** source weights. A source with no box there counts
   as 0, so a box found by one source out of five keeps a fifth of its score.
4. The 500 best fused boxes of the image are kept.

**Two levels.** Detectors are fused first with equal weights (their scores are on similar scales and
they make similar errors); that fusion then enters a second WBF at weight 5 against each MLLM at
weight 1 (weights tuned on dev in November and frozen; never re-tuned here). An MLLM's confidence
thus moves a detector box up when the MLLM agrees, and a box only the MLLM found enters with
1/(5+k) of its score: MLLMs re-rank more than they add.

**What WBF does and does not do.**
- Agreement is the ranking signal: an object every source finds keeps a high score; a confident box
  from one source alone is pushed down (a 0.93 SAM 3 box no other source sees gets 0.19 in `five`).
- Fused scores are not probabilities, only an order (all the metric uses).
- A fused box is an average: one loose source box pulls it (hence tightening MLLM boxes first).
- Two classes on one object both survive (wrong-class boxes are not merged away).

The worked example below re-runs the fusion of the five detector sources on one object and checks
it against the stored fused box.
"""),
    C('viz.wbf_demo("aircraft-turnaround-dataset", "test/6", gt_index=2)'),
]

# --------------------------------------------------------------------------------------- X.3
RESULTS = [
    M("""
### X.3 Results: each source alone, the fusions, and what each component adds

#### X.3.1 Protocol of the ablations (fixed before any test number, `logs/question.txt` Q8)

One study per setting starts from a **full** configuration (every detector fused at equal weights;
that fusion at weight 5 + every MLLM at weight 1, MLLM boxes tightened; in `zero_shot_llm_names`
also the judge) and measures, on dev, the mAP lost when each component is removed. Then:
1. **Backward elimination on dev**: drop the component whose removal costs least, as long as
   removing it does not lower dev mAP; stop when every remaining component helps on dev.
2. **One-shot test confirmation**: a remaining component is kept only if removing it costs at least
   **0.3 mAP on the 95 held-out test datasets** (the full test without the 5 dev datasets). The
   final configuration is then scored once on dev and on the full test.

Weights and IoU are never re-tuned. **Sparse dev labels.** The dev split is itself a 10-shot sample
(1.5 boxes per image against 8.4 on test), so dev penalises correct boxes that nobody labelled; a
component that adds recall can look useless on dev. This is why dev only decides what is removed and
the test (complete labels, 95 datasets never used for tuning) must confirm each remaining component;
dev AP50 is shown next to dev mAP. The test numbers of the removed components are reported but never
used to put a component back. Scorer: `python -m ovannot.rf100vl.tune_fusion ablate <study>
--stage dev|test` (in memory, from the caches; studies in
[`ablations.yaml`](../configs/pipelines/p10_fusion/ablations.yaml)).
"""),
    M("#### X.3.2 Each source alone (dev and full test)"),
    C("""vs.variants_table(["sam3", "mmgdino_l", "mmgdino_b", "yoloe", "mllm_q9", "mllm_q122",
                   "mllm_q122_tight", "mllm_ml4", "mllm_ml4_tight", "mllm_glm", "mllm_glm_tight",
                   "sam3_mx", "mmgdino_l_mx"])"""),
    M("#### X.3.3 Setting `zero_shot` (verbatim names): ablation"),
    C(
        'vs.ablation_table("zero_shot")\nvs.ablation_bars("zero_shot", "zero_shot: mAP lost when one component is removed")'
    ),
    C('vs.elimination("zero_shot")'),
    M("#### X.3.4 Setting `zero_shot_llm_names`: ablation (judge, tightening, YOLOE, MLLMs)"),
    C(
        'vs.ablation_table("zero_shot_llm_names")\nvs.ablation_bars("zero_shot_llm_names", "zero_shot_llm_names: mAP lost when one component is removed")'
    ),
    C('vs.elimination("zero_shot_llm_names")'),
    M("#### X.3.5 Efficient pipelines (≤ 0.3 GPU-s per image, no per-image API call)"),
    C('vs.efficient_grid("efficient_zero_shot")'),
    C('vs.efficient_grid("efficient_zero_shot_llm_names")'),
    M("""#### X.3.6 The chosen pipelines

What the ablations keep (full test, `metrics/ablation/*_all_test.json`):
- **`zero_shot`** (verbatim names only). The strict detector fusion SAM 3 + MM-GDINO-L +
  MM-GDINO-B (`zs_det3`) reaches 19.18; dropping MM-GDINO-B (`zs_det`) gives the same mAP. Adding
  the three MLLMs' tightened boxes (`zs_best`) lifts it to 26.94, 1.26 below the best
  `zero_shot_llm_names` pipeline: most of the gain of the project does not need rewritten names.
  Every MLLM, SAM 3, MM-GDINO-L and tightening pass the 0.3 bar on the held-out datasets; YOLOE
  (+0.22) does not.
- **`zero_shot_llm_names`**: `top_tight` (28.21) is confirmed as it was: judge +0.32,
  tightening +0.33, YOLOE -0.02 (removed).
- **Efficient** (≤ 0.3 GPU-s/img, no per-image API call): `zs_eff` = SAM 3 + YOLOE + Qwen3.5-9B
  boxes, 18.97; `zsl_eff` = SAM 3 with LLM names + Qwen3.5-9B boxes, 20.68.
- Dev and test agree on the sign of every component except YOLOE in
  `zero_shot_llm_names` (dev +0.31, test -0.02); the test confirmation removed only YOLOE.
"""),
    C(
        """vs.variants_table(["zs_det3", "zs_det", "zs_best", "zs_eff", "five", "five_judged", "top_tight", "zsl_eff", "fs_bl", "fs_top"])"""
    ),
    C("""vs.cost_plot([("SAM 3", "sam3", "detector"), ("MM-GDINO-L", "mmgdino_l", "detector"),
              ("MM-GDINO-B", "mmgdino_b", "detector"), ("YOLOE", "yoloe", "detector"),
              ("sam3_mx", "sam3_mx", "detector"), ("Qwen 9B", "mllm_q9", "mllm"),
              ("Qwen 122B", "mllm_q122", "mllm"), ("Mistral L4", "mllm_ml4", "mllm"),
              ("GLM 5.3", "mllm_glm", "mllm"), ("zs best", "zs_best", "fusion"),
              ("zs efficient", "zs_eff", "fusion"), ("llm-names best", "top_tight", "fusion"),
              ("llm-names efficient", "zsl_eff", "fusion")],
             "Full test: mAP against GPU cost per image")"""),
]

# --------------------------------------------------------------------------------------- X.4
EXAMPLES_CELLS = [
    M("""
### X.4 Examples on test images of several domains

Green = ground truth; each panel shows the pipeline's top-N boxes (N = number of ground-truth boxes):
blue = correct (IoU ≥ 0.5, right class), purple = duplicate, orange = right place but wrong class,
red = no object there. Columns: SAM 3 and YOLOE alone (verbatim names), Mistral Large 4 alone (one
call per image), and the chosen pipelines.
"""),
    C(f"viz.compare({EXAMPLES[:3]!r}, {PANELS!r})"),
    C(f"viz.compare({EXAMPLES[3:]!r}, {PANELS!r})"),
]


def cells() -> list:
    return [INTRO, HEAD, *SOURCES, *WBF, *RESULTS, *EXAMPLES_CELLS]
