"""Generate and execute the RF100-VL result notebooks (CPU only, cached predictions).

Usage (login node, x86 tooling venv):
    source scripts/env.sh && python scripts/build_report.py [names ...] [--no-exec]

Writes ``results/REPORT_FULL.ipynb`` (the full report: text, tables and images) and the detailed
notebooks ``results/notebooks/<name>.ipynb`` (the same test images across pipelines, failure
modes), executed in place (outputs saved). Drawing code lives in ``ovannot.rf100vl.viz``; every
number is read from ``results/metrics/`` (no model call, no new number). Figures are JPEG at 160 dpi.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
WD = ROOT.parent  # $WORKING_DIR (caches go to $WORKING_DIR/.cache, never in the repo)


def M(text: str):
    return nbformat.v4.new_markdown_cell(text.strip("\n"))


def C(code: str):
    return nbformat.v4.new_code_cell(code.strip("\n"))


HEAD = C("""
%matplotlib inline
from ovannot.rf100vl import viz
viz.setup()
viz.legend()
""")

PENDING: list = []  # every result is in; kept so that a new round can list pending files

FIG_IMAGES = [  # varied domains, all in mt2 (so every mini-test pipeline has them)
    ("zebrasatasturias", "test/16"),
    ("invoice-processing", "test/6"),
    ("aquarium-combined", "test/61"),
    ("aircraft-turnaround-dataset", "test/6"),
    ("dentalai", "test/121"),
    ("everdaynew", "test/1"),
    ("actions", "test/205"),
]


MT5_ROWS = """[
    ("SAM 3", "B/B_ref_sam3_mt5_all_test"), ("five", "B/B_ref_five_mt5_all_test"),
    ("Sonnet 5.5", "B/B_sonnet_mt5_all_test"), ("GPT-5.6", "B/B_gpt_mt5_all_test"),
    ("GLM 5.3 flash", "B/B_glmf_mt5_all_test"), ("Mistral Large 4", "B/B_ml4_mt5_all_test"),
    ("Qwen3-VL-30B", "B/B_q3vl30_mt5_all_test"), ("Qwen3.5-122B", "B/q122_mt5_all_test"),
    ("Qwen3.5-9B", "B/q9_mt5_all_test"),
    ("five + Sonnet (W 5)", "B/five+B_sonnet_w5_mt5_all_test"),
    ("five + GPT (W 1)", "B/five+B_gpt_w1_mt5_all_test"),
    ("five + GLM (W 1)", "B/five+B_glmf_w1_mt5_all_test"),
    ("five + Mistral L4 (W 1)", "B/five+B_ml4_w1_mt5_all_test"),
    ("five + Qwen3-VL-30B (W 1)", "B/five+B_q3vl30_w1_mt5_all_test"),
    ("five + Qwen 122B (W 1)", "B/five+q122_w1_mt5_all_test"),
    ("five + Qwen 9B (W 1)", "B/five+q9_w1_mt5_all_test"),
    ("Sonnet v2 alone (round 2)", "B/B2_sonnet_v2_mt5_all_test"),
    ("Mistral L4 v2 alone (round 2)", "B/B2_ml4_v2low_mt5_all_test"),
    ("five + Sonnet v2 (W 5, round 2)", "B/B2_five_sonnetv2_w5_mt5_all_test"),
    ("**five + Sonnet v2 + ML4 v2 (5:5:1)**", "B/B2_five_sonnetv2_ml4_mt5_all_test"),
    ("five + Q122 + ML4 v2 + GLM v2", "zs_five_q122_ml4v2_glmv2_mt5_all_test"),
    ("all nine full-test sources, equal weights (`all9`)", "zs_all9_mt5_all_test"),
    ("all twelve sources, equal weights (`all12`)", "zs_all12_mt5_all_test"),
]"""

NB: dict[str, list] = {}

# ============================================================================ REPORT_FULL
V3_DEV = """[
    ("Qwen3.5-122B agent v3, 0-shot (`zero_shot`)", "p30_v3_q122_s0_agent_dev10_dev_valid"),
    ("Qwen3.5-122B agent v3, 1-shot (`few_shot`: + 1 labelled train image)", "p30_v3_q122_s1_agent_dev10_dev_valid"),
    ("SAM 3 alone (`zero_shot`)", "p30_ref_sam3_agent_dev10_dev_valid"),
    ("`five` (`zero_shot`)", "p30_ref_five_agent_dev10_dev_valid"),
    ("`all9` (`zero_shot`)", "p30_ref_all9_agent_dev10_dev_valid"),
    ("`top_tight` (`zero_shot`)", "p30_ref_top_tight_agent_dev10_dev_valid"),
]"""
V3_TEST = V3_DEV.replace("agent_dev10_dev_valid", "agent_test10_all_test")

AGENT_V3_CELLS: list = [
    M("""
### 5.2 Simplified agent, 0-shot and 1-shot (2026-11-30)

**What it is.** Version 3 of the agent of §5.1, decided by the owner on 2026-11-30
(`logs/question.txt`): the same harness, the same four tools and the same SAM 3 server, a short system
prompt (the owner's wording plus the scoring rules) and no candidates: like C1, the agent starts
from the image and the class names, and its submission is scored as it is (no merge with a fusion;
`logs/question.txt` Q7). Two settings, which are **not comparable with each other**:
- **0-shot** (`zero_shot`): the image and the class names.
- **1-shot** (`few_shot`): also one labelled image of the dataset's official 10-shot `train` split,
  sent first, with its boxes drawn and listed with their class (user prompt `user_v3_1shot.txt`).
  The example is the train image that shows the most classes (ties: fewest boxes, then the lowest
  id; `ovannot.rf100vl.agent.run.pick_example`), so that one image shows as many classes as
  possible. It uses train labels only, never the image being annotated. The 10-shot split is
  sparsely labelled (§10), so most examples show one or two boxes (table below).

**Set-up.** Qwen3.5-122B-A10B served by vLLM (2 B200, tensor parallel 2) with OpenAI-style tool
calling, driven by the open loop `ovannot.rf100vl.agent.openloop` (images returned by a tool go
back in a user message; only the last two such messages are kept): temperature 0, thinking off,
at most 8192 output tokens per turn, 12 tool calls before `submit`, 16 turns, 1200 s per image.
Images: **agent dev10** = 2 `valid` images of each of the 5 dev datasets
(`configs/rf100vl/lists/agent_dev10_valid.json`), **agent test10** = 1 mt2 test image of each of
10 non-dev datasets, one per domain first, seeded (`agent_test10_test.json`). The prompts were
written before any run and nothing was tuned on dev; the four runs went through one GPU job
(job 190194, 2026-12-01 17:58–18:09, 2 GPUs, 11 min 48 s per `sacct`, plus the SAM 3 tool server
on one GPU).
"""),
    C("""viz.agent_runs([("Qwen3.5-122B v3 0-shot, dev10", "v3_q122_s0_dev"),
                ("Qwen3.5-122B v3 1-shot, dev10", "v3_q122_s1_dev"),
                ("Qwen3.5-122B v3 0-shot, test10", "v3_q122_s0_test"),
                ("Qwen3.5-122B v3 1-shot, test10", "v3_q122_s1_test")])"""),
    M("""
**Prompts, verbatim** (`configs/rf100vl/agent/prompts/`). The user text is filled with the image
size, the number of classes, the class names as a JSON list and, for 1-shot, the example's size and
boxes (`Session.example_text`).
"""),
    C("""for f in ["system_v3.md", "user_v3.txt", "user_v3_1shot.txt"]:
    viz.prompt_file(f"configs/rf100vl/agent/prompts/{f}")"""),
    M("""
**The 1-shot example of each dataset** (read from the train annotations with the harness's own
`pick_example`):
"""),
    C('viz.agent_examples(["agent_dev10_valid", "agent_test10_test"])'),
    M("""
**Results on dev first** (agent dev10: 10 images, 5 datasets), against four zero-shot pipelines on
the same images. Results files written by `python -m ovannot.rf100vl.recipe p30_agent --split valid
--group dev --store`. With 2 images per dataset and 5 datasets, one image moves the mean by up to
10 mAP: AGENTS.md calls differences under 2 (mt5, 500 images) and 3 (mt2, 200 images) mAP noise,
and these sets are 20 to 50 times smaller. The dev labels are also sparse (§10): SAM 3 alone
scores above `five` here.
"""),
    C(f"""viz.table({V3_DEV}, domains=False, dist=False)
viz.ds_table(list(viz.per_ds("p30_v3_q122_s0_agent_dev10_dev_valid")), {V3_DEV})"""),
    M("""
**Then the test** (agent test10: 10 images, 10 datasets, one image each, so the per-dataset column
is the image's mAP). Both settings were run on dev before, with the same frozen prompts, so both
are reported; 1-shot stays a `few_shot` row and is not ranked with the zero-shot ones.
"""),
    C(f"""viz.table({V3_TEST}, domains=False, dist=False)
viz.ds_table(list(viz.per_ds("p30_v3_q122_s0_agent_test10_all_test")), {V3_TEST})"""),
    M("""
**What the runs did** (from the records and tool logs; zero model calls to compute):
"""),
    C("viz.agent_v3_stats()"),
    M("""
**What 1-shot changes, image by image** (all submitted boxes, matched at IoU 0.5):
"""),
    C("""viz.agent_pair("v3_q122_s0_dev", "v3_q122_s1_dev", "0-shot", "1-shot")
viz.agent_pair("v3_q122_s0_test", "v3_q122_s1_test", "0-shot", "1-shot")"""),
    M("""
**What to conclude.**
- **The agent is below every fusion on the same images**, in both settings: on test 31.77 (0-shot)
  and 30.16 (1-shot) against 44.26 for `five` and 52.64 for `top_tight`; on dev 24.00 and 30.51
  against 36.25 to 43.24. On test it is at the level of SAM 3 alone (32.88), the detector it calls
  (inside the noise); on dev well below it.
- **Every run is complete and none failed**: 10 / 10 images per run, audit ok, a submission for
  each image, no failed model call, no empty submission. It submits more boxes than there are
  ground-truth boxes; the losses are wrong classes and boxes on objects nobody labelled, not
  missing submissions. Examples: on `halo-infinite-angel-videogame` the box is right but labelled
  `friendly` against SAM 3's own `enemy` at 0.90 (below); on `screwdetectclassification` the two
  `Philips Screw` are submitted as `Torx Screw` (0-shot) or `Pozidriv Screw` (1-shot); on
  `ufba-425` (tooth numbers) it submits 23 and 32 numbered teeth on the two images, none with
  the right number.
- **1-shot vs 0-shot: no evidence of an effect.** Dev 24.00 → 30.51, test 31.77 → 30.16. The dev
  gain is one image: on `into-the-vale` `valid/2` the deer becomes `Buck` instead of `Antlerless`
  (the dataset goes from 25 to 100, worth +15 on the dev mean), while `apoce` drops from 30.0 to
  7.6. And that one change does not come from the example, which shows a raccoon: the 1-shot run
  happened to query SAM 3 with "buck" (0.98) and to zoom on the whole animal (traces below). At
  temperature 0, any change in the first message changes the whole trajectory. On test, 8 of the
  10 images get the same classes and the same true positives in both settings.
- **Tool use.** The agent stops early on simple images (`detect`, `show_boxes`, `submit`) and uses
  most of the budget on dense or coded ones (ufba-425, apoce, screws). The only tool errors are 6
  zooms outside the image on one dev image (the same region asked 5 times). 1-shot uses fewer
  calls (test 4.5 vs 5.3 per image) and fewer tokens; about 30k input tokens per test image, 11 to
  14 s.
"""),
    M("""
#### Example: right box, wrong class (`halo-infinite-angel-videogame`, `test/51`)

Ground truth: one `enemy` and its `enemy-head`. The zero-shot pipelines put `enemy` first; the
agent, in both settings, submits the same two boxes as `friendly` and `friendly-head`, so the image
scores 0. The 0-shot trace shows why: it reads the yellow marker above the character as a sign of a
friendly unit, then queries SAM 3 with "enemy", gets the same box at 0.90, notes the conflict and
keeps its own reading. The 1-shot example (one `enemy` and one `friendly` drawn, below) did not
change the answer.
"""),
    C("""viz.compare([("halo-infinite-angel-videogame", "test/51")],
            ["SAM 3", "five", "best (28.21)", "Qwen v3 0-shot", "Qwen v3 1-shot"], show_labels=True,
            label_len=14, col_w=3.2)
viz.agent_open_trace("v3_q122_s0_test", "halo-infinite-angel-videogame", "test/51", chars=600)
viz.agent_example("halo-infinite-angel-videogame", "test", "test/51")"""),
    M("""
#### Example: the one image that moves the dev mean (`into-the-vale`, `valid/2`)

Ground truth: one `Buck`. Same box in both settings; 0-shot labels it `Antlerless`, 1-shot `Buck`.
The example given to the 1-shot run shows a raccoon only:
"""),
    C("""viz.compare([("into-the-vale", "valid/2")], ["SAM 3", "five", "Qwen v3 0-shot dev", "Qwen v3 1-shot dev"],
            show_labels=True, label_len=14, col_w=3.4)
viz.agent_example("into-the-vale", "valid", "valid/2")
viz.agent_open_trace("v3_q122_s0_dev", "into-the-vale", "valid/2", chars=500)
viz.agent_open_trace("v3_q122_s1_dev", "into-the-vale", "valid/2", chars=500)"""),
    M("""
**Not run.** The owner's plan also listed Claude Opus 5.5 (Claude Code CLI), gpt-6.2-astra
(Codex CLI, reasoning effort medium and high on dev, the better one on test), Mistral Large 4 and
GLM 5.3 flash (Mistral API, caps $0.6 and $0.3 per run set) on the same 10 + 10 images, 0-shot and
1-shot. None of these runs was made: no output, no number. Their commands are in
[`recipe.yaml`](../configs/pipelines/p30_agent/recipe.yaml) (`model_steps`).
"""),
]

FULL_ROWS = """[
    ("SAM 3 (raw names)", "zs_sam3_all_test"), ("MM-GDINO-L (raw names)", "zs_mmgdino_l_all_test"),
    ("MM-GDINO-B (raw names)", "zs_mmgdino_b_all_test"), ("sam3_mx: SAM 3 + LLM names", "zs_sam3_mx_all_test"),
    ("eff3", "zs_eff3_all_test"), ("five", "zs_five_all_test"),
    ("Qwen3.5-9B alone", "zs_mllm_q9_all_test"), ("Qwen3.5-122B alone", "zs_mllm_q122_all_test"),
    ("Qwen3.5-122B alone + SAM 3 tightening", "A/A_tight_mllm_q122_all_test"),
    ("GLM 5.3 flash v2 alone (API)", "zs_mllm_glmv2_all_test"),
    ("Mistral L4 v2 alone (API)", "zs_mllm_ml4v2_all_test"),
    ("distilled MM-GDINO-B (+ unlabelled images)", "zs_distill5q_t0.3_all_test"),
    ("eff3 + Qwen 9B", "zs_eff3_mllmq9_all_test"),
    ("five + verifier", "zs_top_q122_all_test"),
    ("five + Qwen 122B (open only)", "zs_five_mllmq122_all_test"),
    ("five + verifier + Qwen 122B (open only)", "zs_top_q122_mllm_q122_all_test"),
    ("five + ML4 v2 (API)", "zs_five_mllmml4v2_all_test"),
    ("five + Q122 + ML4 v2 (API)", "zs_five_q122_ml4v2_all_test"),
    ("five + Q122 + ML4 v2 + GLM v2 (API)", "zs_five_q122_ml4v2_glmv2_all_test"),
    ("five + verifier + Q122 + ML4 v2 + GLM v2 (`top`)", "zs_top_q122_4way_all_test"),
    ("all nine sources, equal weights (`all9`)", "zs_all9_all_test"),
    ("five + tightened Q122 + ML4 v2 + GLM v2", "zs_five_4way_tight_all_test"),
    ("**zero-shot best: five + verifier + tightened Q122 + ML4 v2 + GLM v2 (`top_tight`)**", "zs_five_q122_4way_tight_all_test"),
    ("10-shot efficient (fs_b_eff3_4)", "fs_b_eff3_4_all_test"),
    ("10-shot top (fs_bl_five)", "fs_bl_five_all_test"),
]"""

METRIC_TEXT = """
### 1.1 How one image is scored

**What a pipeline outputs.** For each image, a list of boxes `[x0, y0, x1, y1]` (pixels), each with
one class of the dataset and a score. Up to 500 boxes per image, no threshold: the metric only uses
the order of the scores, so a pipeline loses nothing by adding low-scored boxes.

**AP of one class at one IoU threshold t.** All the boxes of class c are sorted by score (over all
the test images of the dataset). Going down the list, a box is a *true positive* if it overlaps a
ground-truth box of class c not yet taken with IoU ≥ t (IoU = area of the intersection / area of
the union), and a *false positive* otherwise: wrong place, box too loose or too tight, or a second
box on an object already taken (duplicate). After each box, precision = TP / boxes so far,
recall = TP / ground-truth boxes. AP = the mean of the interpolated precision (best precision at
this recall or beyond) at the 101 recall levels 0, 0.01, …, 1. A missed object caps the recall:
the precision counts as 0 beyond it.

**mAP@[.50:.95]** (the number of this report) = the mean of AP over the 10 thresholds t = 0.50,
0.55, …, 0.95 and over the classes. AP50 uses t = 0.50 only. A box at IoU 0.8 with its object is a
true positive for 7 of the 10 thresholds: the metric rewards tight boxes as much as found objects.
How the AP of each pipeline changes with the threshold, from t = 0.05 to 0.95, is plotted in §2.5.

**One image vs. the dataset.** The tables below score each example image alone, with the same
frozen code (`ovannot.eval.detection.coco_map`). Two differences with the reported numbers:
- On one image, only the classes boxed in that image count. A box of a class absent from the image
  costs nothing there; on the dataset it is a false positive of that class.
- On the dataset, the boxes of all the images are ranked together: a confident false positive on
  one image pushes down the true positives of every other image. The dataset mAP (last column) is
  therefore not the mean of per-image numbers. The reported number is then the mean over the
  100 datasets.

The figures show the N best boxes **over all classes**, while AP is computed **per class**: a
wrong-class box ranked above the right one hides it in the figure but does not lower the image's
AP for the right class (example 6).

**Calibrating the metric with the ground truth.** Each table starts with rows that score the
ground truth itself (every box with score 1), modified: the exact ground truth (100); every box
shifted so that its IoU with its object is 0.8 or 0.6 (about 70 and 30: tightness alone);
the largest box removed (one missed object); one false positive added, ranked first or last (the
same error costs something or nothing depending only on its score).
"""

WBF_TEXT = """
### 1.2 Weighted box fusion (WBF)

Most pipelines combine the boxes of several *sources*: detectors, the same detector queried with
other names, MLLMs. Each source gives its own, slightly different box for an object; keeping them
all would leave several boxes per object, i.e. duplicates, which AP counts as false positives. WBF
merges the boxes that describe the same object into one box. Implementation:
`ovannot.rf100vl.fusion.wbf` (after Solovyev et al. 2021); it runs on CPU on the cached boxes.

**Algorithm**, for each image and each class separately (boxes of different classes are never
merged):
1. Each box's score is multiplied by the weight of its source; the boxes are sorted by this score.
2. Going down the list, a box is compared with the fused boxes built so far. If its best IoU is
   above the threshold (0.7 in every fusion of this report), it joins that cluster, and the
   cluster's fused box becomes the mean of its members' coordinates weighted by their scores.
   Otherwise it starts a new cluster.
3. The score of a fused box is the weighted mean over **all** sources of each source's best score
   in the cluster: score = Σ_s w_s · best_s / Σ_s w_s. A source with no box in the cluster counts
   as 0. Several boxes of one source move the coordinates but count once in the score.
4. The 500 best fused boxes of the image are kept.

**Consequences.**
- Agreement becomes the ranking signal: an object found confidently by every source keeps a high
  score; a box found by one source out of five keeps at most a fifth of its score.
- The scores of a fusion are not probabilities and are lower than those of its sources (a 0.93
  SAM 3 box that no other source sees gets 0.19 in `five`).
- Wrong-class and right-class boxes on the same object are not merged: both survive (example 6).
- A fused box is an average: one loose source box pulls it.

**Where it is used** (IoU 0.7; weights chosen on dev, §4.4 and §4.5):

| fusion | sources : weights |
|---|---|
| `sam3_mx` (self-fusion) | one source, SAM 3 queried with every LLM phrase of a class: merges the boxes the phrases find on the same object |
| `eff3` | SAM 3 : `sam3_mx` : MM-GDINO-B = 1 : 1 : 1 |
| `five` | SAM 3 : MM-GDINO-L : MM-GDINO-B : SAM 3 + LLM phrases : MM-GDINO-L + LLM phrases = 1 : 1 : 1 : 1 : 1 |
| `five` + one MLLM | `five` : MLLM = 5 : W (W = 1, or 5 for Claude Sonnet / Opus) |
| zero-shot top | re-scored `five` : Qwen3.5-122B : Mistral Large 4 : GLM 5.3 flash = 5 : 1 : 1 : 1 |

**Two fusions of `five`, recomputed.** Below, the WBF is re-run on the cached source boxes for one
object and checked against the stored `five` box. Each panel shows one source's boxes in the
cluster (with their scores), the last one the fused box.

*An aircraft seen by all five sources:* the fused score stays high and the box is ranked near the
top of the image.
"""

WBF_TEXT_2 = """
*The tall crossing of example 1:* MM-GDINO-L and -B find nothing there, raw-name SAM 3 is barely
confident (SAM 3's score is a box score times the probability that the queried concept is in the
image at all, and `zebra-cross` is a dataset name, not a common phrase); the two runs with LLM
phrases ("pedestrian crosswalk markings", …) find it. The mean over five sources gives a low score: `five` does
have a box on the whole object, but ranks it below the two fragments of example 1.
"""


EXAMPLES_INTRO = """
### 1.3 Seven test images

One test image per domain, used throughout this report. For each: what the models are given
(the class names; the full prompts are shown for the first image), the image alone at full
resolution (to try the task yourself), then the ground truth and the top-N boxes of three
pipelines (`SAM 3` alone on the raw names, the detector fusion `five`, the zero-shot top
pipeline), the score of the image, and what to look at.
"""

EXAMPLE_NOTES = {
    "zebrasatasturias": """
**What to look at.** One class, `zebra-cross`, on an aerial view. All three pipelines find most
crossings: AP50 is high. Two things lower the mAP:
- **Box extent.** The annotators drew loose boxes, with a margin around the stripes; the
  pipelines box the stripes themselves. Their true positives lie almost entirely inside the
  ground-truth boxes (last column of the box table) with a modest IoU, so they pass the low
  thresholds and fail from about 0.75 up (AP per IoU column). This costs more than anything else
  on this image.
- **One box for two stretches.** At the top left, the annotators drew one tall box over two
  stretches of stripes; the pipelines box each stretch. Each piece has IoU < 0.5 with the tall box,
  so both count as false positives and the tall box as missed: COCO counts one box per object, and
  what one "object" is here is an annotation choice. The *fragments merged* row replaces the two
  pieces by their union (a diagnostic, not a pipeline): it shows what this choice costs.
""",
    "invoice-processing": """
**What to look at.** The task is to locate 8 fields of an invoice. The annotators boxed: the
sender's name (`company`, "Saffron Design") and the address under it (`address`), the BILL TO block
(`billto`), the invoice number line (`invoice_number`), the invoice date and due date lines (two
`date`), the item table (`table`), the subtotal / GST / TOTAL block (`total`) and the bank details
(`payment_info`). The SHIP TO block matches no class and is not boxed.
- The detectors do not read the layout: SAM 3 puts `date` on numbers (dates, amounts, the account
  number), `five` puts `company` on the big INVOICE title, the logo and the signature (none of them
  boxed). Image mAP close to 0.
- `top` gets the MLLMs' reading of the document: it finds the table, the sender's address, the
  bank details and the BILL TO block. Its `date` boxes cover the date values only, while the
  ground truth boxes the whole line with its label ("INVOICE DATE 29/01/2019"): IoU < 0.5, false
  positives. Its `address` boxes on the BILL TO and SHIP TO blocks are real addresses, but the first
  is boxed as `billto` and the second not at all; its `company` box is on the logo.
- These conventions (label included or not, which address counts) cannot be guessed from the class
  names: that is the limit of the zero-shot setting on documents.
""",
    "aquarium-combined": """
**What to look at.** Seven classes of aquarium animals; the image is shown sideways, as stored
(the ground truth is drawn in the same orientation). The annotators boxed 10 `fish` and 1 `shark`
(the tall box on the right, a large dark shape).
- The red box at the top, ranked high by every pipeline, is a turtle, labelled `fish`. Turtles
  are not a class of this dataset, so the annotators rightly left it unboxed: it is a real false
  positive.
- No pipeline boxes the shark as annotated: its AP is low, and it weighs as much as the 10 fish
  in the image's mAP (mean over classes).
- `SAM 3` alone scores highest here: on clear natural images, the fusion and the MLLMs add little
  and can reorder well-ranked boxes.
""",
    "aircraft-turnaround-dataset": """
**What to look at.** Five classes of an airport apron. The annotators boxed 4 `Aircraft` (two
overlapping on the left) and 3 `Connected Pushback Tug` (the small tractors at the aircraft noses).
**The colours** say why each box counts or not, at IoU 0.5:
- blue: right class, on an object not yet taken (true positive);
- orange: on a pushback tug, but named `Cargo Loading Equipment` or `Connected Catering Truck` —
  at this size the vehicle types are hard to tell apart;
- purple (in `top`): a second `Aircraft` box on an aircraft already found by a better-scored box:
  a duplicate, counted as a false positive;
- red: a box where nothing is annotated (`five`, `top`: a vehicle under the right-hand aircraft;
  `SAM 3`: a small box on a part of the far-left aircraft).
In `top`, the middle tug carries two boxes: the right class (blue) and `Cargo Loading Equipment`
(orange). These are all errors of the pipelines, all counted by the metric; the colours only say
which kind.
""",
    "dentalai": """
**What to look at.** Four classes on a panoramic dental X-ray. The annotators boxed 3 `Fillings`
(the small bright spots), 2 `Impacted Tooth` (the wisdom teeth at both ends) and 1 `Implant`.
- The detectors, trained on natural images, see "teeth" and put `Impacted Tooth` on ordinary teeth
  with high scores (red). A filling is found at the right place but called `Impacted Tooth` (orange).
- `top` ranks one impacted tooth first (the verifier and the MLLMs help ranking): its
  `Impacted Tooth` AP is the only clearly non-zero class. Medical images are where class names alone
  carry least information.
""",
    "everdaynew": """
**What to look at.** Five classes that differ only by product and weight (creamer 450g, whitener
19g / 1kg / 200g / 400g). Only the six "EveryDay" packs on the fourth shelf are boxed, all as
`… whitener 400g`; the blue "Pure Bursts" packs above belong to no class and are not boxed.
- `SAM 3` boxes Pure Bursts packs as `…whitener 19g` with high scores (red, false positives); the
  shelf tags under them read "DAIRY WHITENER 400g", which does not help.
- `five` and `top` find the six EveryDay packs (orange: right place) but their best-scored class is
  another product or weight (`…creamer 450g`, `…whitener 1kg`). The image score is still high: the right class `… 400g` is predicted on the same
  packs a little lower in the list, and the image's AP only counts the class present in the image;
  the wrong-weight boxes are false positives of the other classes, which cost only on the dataset.
- Telling 200g from 400g on a photo of the pack is hardly possible: a limit of the class names, not
  of the detectors.
""",
    "actions": """
**What to look at.** Five volleyball actions (`Attack`, `Block`, `Defense`, `Serve`, `Set`) and
`ball`. Only the players doing the action of the moment are boxed: here the two blockers jumping at
the net, and the ball. The other players get no box.
- `five` and `top` put `Defense` on back-court players (red: nothing annotated there); `top` ranks
  one blocker third.
- An action is a moment, not an object: the name alone does not say which player to box. The ball
  is small and its boxes have IoU just above 0.5: they count at AP50, not at the strict thresholds.
""",
}


def example_cells(k: int, ds: str, iid: str) -> list:
    pipes = ["SAM 3", "five", "top"]
    ncols = 4 if ds == "everdaynew" else 2  # tall image: the four panels in one row
    col_w = 4.2 if ncols == 4 else 6.5
    return [
        M(f"#### Example {k + 1}: `{ds}` ({viz_domain(ds)}), image `{iid}`"),
        C(f"viz.model_inputs({ds!r}, {iid!r}, full={k == 0})"),
        C(f"viz.blank({ds!r}, {iid!r})"),
        C(
            f"viz.compare([({ds!r}, {iid!r})], {pipes!r}, show_labels=True, label_len=22,\n"
            f"            ncols={ncols}, col_w={col_w}, max_side=1000)"
        ),
        C(f"viz.image_scores({ds!r}, {iid!r})"),
        M(EXAMPLE_NOTES[ds]),
    ]


SAM3MX_INTRO = """
**Two test images, SAM 3 on the raw names vs `sam3_mx`.** For each: the class names and the
phrases the LLM wrote for them (the only thing that differs between the two pipelines), the ground
truth and the top-N boxes of each pipeline, and the score of the image (table read as in §1.1; the
`five` and top rows are given for reference).
"""

SAM3MX_IMAGES = [
    (
        "mahjong",
        "test/191",
        """
**What to look at.** 34 classes, one per mahjong tile: `Bamboo 1–9`, `Character 1–9`,
`Circle 1–9`, four winds and three dragons (`Red`, `Green`, `White`). Three tiles are boxed:
`Bamboo 5`, `Bamboo 8` and `Character 3` (the ground-truth boxes are looser than the tiles).
- Both pipelines find the three tiles (orange: right place) and name all of them wrong.
  SAM 3 calls all three `White`: the raw name of the white dragon, a blank tile, fits any white
  tile. `sam3_mx` calls all three `Character 1`.
- The phrases say what to count ("tile with five bamboo stalks", "tile with Chinese numeral
  three"), but the detector does not count stalks or read numerals: telling 34 tiles apart is
  recognition, not localisation. Both stay near 0 on this image; the MLLMs of the top pipeline,
  which read the tiles, do much better (last row of the table).
""",
    ),
    (
        "everdaynew",
        "test/1",
        """
**What to look at.** The image of example 6 (§1.3): five classes that differ by product and weight,
only the six EveryDay packs of the fourth shelf boxed, all `…whitener 400g`.
- SAM 3 on the raw names boxes Pure Bursts packs as `…whitener 19g` (red).
- With the phrases, `…whitener 1kg` ("large bulk whitener bag", "big dairy creamer pouch",
  "whitener sack") takes the best scores, on Pure Bursts packs (red) and on EveryDay packs
  (orange); one EveryDay pack is found as `…whitener 400g` (blue). The image score rises because
  the right class is ranked higher, but the phrases cannot separate weights either: `…400g` became
  "medium whitener jar", "creamer powder pouch", "standard whitener pack".
""",
    ),
]


def sam3mx_cells(ds: str, iid: str, note: str) -> list:
    pipes = ("SAM 3", "sam3_mx", "five", "top")
    return [
        M(f"#### `{ds}` ({viz_domain(ds)}), image `{iid}`"),
        C(f"viz.model_inputs({ds!r}, {iid!r}, full=False)"),
        C(
            f'viz.compare([({ds!r}, {iid!r})], ["SAM 3", "sam3_mx"], show_labels=True, '
            f"label_len=22,\n            ncols=3, col_w=5.0, max_side=1000)"
        ),
        C(f"viz.image_scores({ds!r}, {iid!r}, pipes={pipes!r})"),
        M(note),
    ]


def viz_domain(ds: str) -> str:
    import json

    return json.loads((ROOT / "configs/rf100vl/domains.json").read_text())["domains"][ds]


def section_cells(module: str, renumber: list[tuple[str, str]] | None = None) -> list:
    """Cells of ``scripts/report_sections/<module>.py`` (A1/A2/A3), or a visible placeholder.

    Guarded import: a missing or failing module never breaks the report build; the placeholder
    says which workstream owns the section and why it is absent. ``renumber`` = regex
    substitutions applied to the markdown cells only (the modules number their sections for a
    standalone preview; the report gives them their place here).
    """
    import importlib
    import re
    import sys
    import traceback

    owner = {"standard": "A1", "builder": "A2", "agents": "A3"}.get(module, "?")
    sys.path.insert(0, str(ROOT / "scripts"))
    try:
        cells = list(importlib.import_module(f"report_sections.{module}").cells())
    except Exception as e:
        tb = traceback.format_exception_only(type(e), e)[-1].strip()
        return [M(f"> **Section pending** (`report_sections.{module}`, owner {owner}): `{tb}`")]
    finally:
        sys.path.remove(str(ROOT / "scripts"))
    for c in cells:
        if c.cell_type == "markdown":
            for pat, rep in renumber or []:
                c.source = re.sub(pat, rep, c.source, flags=re.M)
    return cells


# Section numbers of the three modules -> their place in REPORT_FULL (A4, 2026-12-04).
STANDARD_RENUMBER = [
    (r"^(#+ )X\.", r"\g<1>3."),
    (r"(?<![\w`])X\.(\d)", r"3.\1"),
    (r"sparse labels: §1 caveat", "sparse labels: §1.1 and §5.4"),
    (r", prompt in §3\.2\)", ")"),
    (r"the full request is shown in\n§3\.3\)", "prompt files in\n`configs/rf100vl/prompts/`)"),
    (r"their mt5 results are in §2\.2 and §4\.2\.", "their mt5 results are in §2.2."),
]
AGENTS_RENUMBER = [
    (r"^## 5\. ", "## 4. "),
    (r"^(#+ )5\.(\d)", r"\g<1>4.\2"),
    (r"§5\.(\d)", r"§4.\1"),
    (r"\(§10: ", "(§5.4: "),
]
BUILDER_RENUMBER = [(r"^(#+ )5\.3 ", r"\g<1>4.4 ")]


def lb_cells(k: int) -> str:
    """Code cell rendering section ``k`` of ``results/leaderboard.yaml`` (one table per setting)
    with the leaderboard script itself, so the report and ``leaderboard.md`` cannot disagree."""
    return f"""import sys, yaml
sys.path.insert(0, "../scripts")
import make_leaderboard as lb
spec = yaml.safe_load(open("leaderboard.yaml"))
viz.md(lb.rf100vl_sections({{**spec, "sections": spec["sections"][{k}:{k + 1}], "context": ""}}).rstrip("_\\n"))"""


NB["REPORT_FULL"] = [
    M("""
# RF100-VL detection: pipelines, results and limits (full report)

Version of 2026-12-04 (multi-agent round of 2026-12-02..04: standard pipeline re-ablated with the
settings split, agents v4, pipeline-builder pilot). Every number is read from a results JSON in
[`metrics/`](metrics/), written by `ovannot.rf100vl.evaluate` (official protocol, frozen code) from
cached predictions; every figure is drawn from those caches. Ranked tables:
[`leaderboard.md`](leaderboard.md).

**Plan.** §1 the task, the data and how a score is computed (worked example). §2 the global
leaderboard, one table per evaluation set and setting, and AP against the IoU threshold. §3 the
standard pipeline ([`p10_fusion`](../configs/pipelines/p10_fusion/): box sources → weighted box fusion →
optional MLLM judge) and training on labels. §4 agents: an MLLM with tools, 0-shot and 1-shot
([`p30_agent`](../configs/pipelines/p30_agent/)), and an agent that builds a pipeline from the 10 shots
([`p40_builder`](../configs/pipelines/p40_builder/)). §5 limits, efficiency, costs, caveats, where things
are. Detailed notebooks with more images: [`notebooks/`](notebooks/).

**Reading the images.** Each panel shows one test image with the ground truth in green and the
pipeline's top-N boxes over all classes (N = number of ground-truth boxes): blue = correct
(IoU ≥ 0.5, right class), purple = duplicate of an object already found by a better-scored box,
orange = right place, wrong class, red = no ground-truth box there.
"""),
    HEAD,
    M("""
## 0. Headline

Settings are never mixed (§1.1): **`zero_shot`** = image + verbatim class names (the setting of
every published zero-shot number); **`zero_shot_llm_names`** = an LLM first rewrites the class
names from the names alone (owner's decision of 2026-12-02: a separate setting); **`few_shot`** =
plus the labelled 10-shot `train` split; `few_shot_llm_names` = 10-shot fused with a pipeline that
uses rewritten names.

1. **Zero-shot (verbatim names), full test: 26.94 mAP** (`zs_best`: SAM 3 + MM-GDINO-L fusion +
   the boxes of Qwen3.5-122B, Mistral Large 4 and GLM 5.3 flash, each tightened by SAM 3; images
   sent to the Mistral API), against **15.7 for the best published zero-shot baseline** (named
   MM-Grounding-DINO-L, GroundingDINO or gDino-T depending on the source; identity not settled,
   our MM-GDINO-L run gives 15.86). The detectors alone, fused (`zs_det3`): 19.18. Efficient
   (`zs_eff`, SAM 3 + YOLOE + Qwen3.5-9B boxes, about 0.25 GPU-s per image): 18.97.
2. **With LLM-rewritten names, full test: 28.21** (`top_tight`, every component confirmed by the
   ablation of §3.3); efficient (`zsl_eff`): 20.68. Rewriting the names adds 1.26 to the best
   pipeline: most of the gain does not need it.
3. **10-shot, full test:** 39.38 (`fs_bl`, the two fine-tuned MM-GDINO fused) in `few_shot`, 40.97
   (`fs_top`, + the zero-shot `five`) in `few_shot_llm_names`; best published 41.9 (FT-FSOD).
4. **Agents** (§4): on 10 test images, a GPT-6.2-astra agent (51.73) and a Claude Opus 5.5 agent
   (49.63) are at the level of `top_tight` on the same images (52.64) and far above SAM 3 alone
   (32.88); Opus 1-shot 57.42. Ten images: differences under about 10 mAP are noise. The
   pipeline-builder agent was piloted on 3 dev datasets only (39.9 vs 48.7 for `fs_top` on the
   same datasets): no conclusion.
5. **What limits performance** (§5.1): ranking first (perfect scores on `five`'s own boxes give
   45.0), then box conventions, naming (code-like class names score 0.2 AP zero-shot), and recall.
"""),
    C("""viz.table([("SAM 3 alone (zero_shot)", "zs_sam3_all_test"),
           ("MM-GDINO-L alone, our run of the 15.7 baseline (zero_shot)", "zs_mmgdino_l_all_test"),
           ("zs_det3: 3 detectors fused (zero_shot)", "zs_det3_all_test"),
           ("zs_best (zero_shot)", "zs_best_all_test"),
           ("five (zero_shot_llm_names)", "zs_five_all_test"),
           ("top_tight (zero_shot_llm_names)", "zs_five_q122_4way_tight_all_test"),
           ("fs_bl (few_shot)", "fs_bl_0.7_all_test"),
           ("fs_top (few_shot_llm_names)", "fs_bl_five_all_test")], dist=False)"""),
    M("""
## 1. Task, data and how a score is computed

### 1.1 Task, data, settings, evaluation sets

**RF100-VL**: 100 public Roboflow detection datasets in 7 domains (Aerial, Document, Flora/Fauna,
Industrial, Lab Imaging, Misc, Sport). Test split: 14,446 images, 121,975 boxes. Class names are the
annotators' own: codes (tooth numbers, `L1-L2`), jargon, abbreviations, other languages,
near-synonyms. A pipeline gets an image and the dataset's class names, and returns boxes, each
with one class and a score.

**Settings** (one leaderboard table each; never the dataset name, the split, file paths or test
labels):

| Setting | What the pipeline may use |
|---|---|
| `zero_shot` | the image + the verbatim class names (published zero-shot numbers) |
| `zero_shot_llm_names` | the same, after an LLM rewrote the class names from the names alone |
| `few_shot` | + the labelled 10-shot `train` split (agents: one labelled train image, "1-shot") |
| `few_shot_llm_names` | 10-shot fused with a pipeline using rewritten names (`fs_top`) |
| `distilled_llm_names` | the unlabelled `train` images (pseudo-labels from `five`), never their labels |

**Evaluation sets** (lists in `configs/rf100vl/lists/`); a table never mixes two of them:

| Set | What | Images | Use |
|---|---|---:|---|
| dev | `valid` split of 5 dev datasets: ufba-425, apoce-aerial…, 2024-frc, into-the-vale, paper-parts | 472 | **all tuning**; labels are sparse (1.5 boxes per image vs 8.4 on test, §5.4) |
| agent dev10 / test10 | 2 images per dev dataset / 1 image of each of 10 non-dev test datasets | 10 / 10 | agents v3, v4 |
| full test | `test` split, 100 datasets | 14,446 | every pipeline cheap enough |
| mt10 ⊃ mt5 ⊃ mt2 | 10 / 5 / 2 seeded test images per dataset | 1000 / 500 / 200 | frontier MLLMs, agents v1 |

**Rule for paid models.** API and subscription models (GLM 5.3, Mistral Large 4, Claude, GPT) are
evaluated by default on mt2 or mt5 only; mt10 or the full test needs the owner's explicit OK (rule
of 2026-11-26; Mistral Large 4 v2 and GLM 5.3 flash v2 were run on the full test before it).

**Reading the mini-tests.** Over 1,000 redraws they rank the full-test pipelines like the full test
(Spearman 0.98), but their mAP is inflated (+4.7 to +7.5 on mt5: classes absent from the few images
drop out), so it is never compared with full-test or published numbers. The 95% band of a paired
difference is ±1.3 mAP on mt5 and ±2.0 on mt2: differences under 2 (mt5) or 3 (mt2) are
inconclusive; on 10 images, one image moves the mean by up to 10. Runs cut by a usage limit are
compared only on exactly the same images.

### 1.2 From ground truth and predictions to a score

The protocol is the official one: pycocotools `COCOeval` on boxes, **mAP@[.50:.95]** with **maxDets
= 500**, each dataset separately, then the mean over the 100 datasets
(`src/ovannot/eval/detection.py`, frozen on 2026-11-26 after reproducing the published SAM 3 and
MM-GDINO-L numbers). For one dataset:

1. A prediction is a box, a class and a confidence score. For each class, all predictions on all
   test images are sorted by score, highest first.
2. Matching goes down that list. A prediction is a **true positive (TP)** if its IoU (area of the
   intersection / area of the union) with a ground-truth box of the same class that is not yet
   matched is at least a threshold t; it takes the best such box. Otherwise it is a **false
   positive (FP)**, of one of four kinds:
   - **wrong class**: on an object, but of another class;
   - **duplicate**: a second box on an object already matched by a better-scored box;
   - **loose (or misplaced) box**: on the right object, but with IoU below t;
   - **unmatched**: on nothing that is labelled (background, or a real object nobody labelled).
   A ground-truth box that no prediction matches is a **missed object** (false negative).
3. After each prediction, precision = TP so far / predictions so far, recall = TP so far / ground
   truth boxes of the class. AP = the mean of the interpolated precision (the best precision at
   this recall or beyond) at the 101 recall levels 0, 0.01, …, 1; beyond the last TP the precision
   counts as 0, so a missed object caps the AP.
4. COCO repeats this at the 10 thresholds t = 0.50, 0.55, …, 0.95 and averages: **AP@[.50:.95]**
   of the class (AP50 = t 0.50 only). Then the **mean over the classes** that have ground truth
   (every class weighs the same), then the **mean over the 100 datasets** (every dataset weighs
   the same).

What this means in practice:
- **A false positive costs only if it outranks true positives.** Wrong boxes scored below the last
  correct one change nothing; so pipelines keep every box above score 0.01, up to 500 per image,
  and **the ranking of the scores matters as much as the boxes**.
- **Duplicates are false positives**: outputs of several models are merged by box fusion (WBF,
  §3.2), not concatenated.
- **An unlabelled real object is a false positive**: a partially labelled set (like our dev split)
  punishes the better detector.
- **Tight boxes matter**: a box at IoU 0.8 with its object is a TP at 7 of the 10 thresholds; a
  loose box scores well in AP50 and poorly in mAP (§2.5).
- Classes without ground truth in the test set are left out: predictions for them cost nothing.

### 1.3 Worked example, computed with the frozen evaluation

Two images, two classes (3 cats, 2 dogs), seven predictions, each built to show one case. The
TP/FP status is pycocotools' own matching (same parameters as `coco_map`); the AP numbers come from
`ovannot.eval.detection.coco_map` itself (`viz.metric_walkthrough`).
"""),
    C("viz.metric_walkthrough()"),
    M(METRIC_TEXT.replace("### 1.1 How one image is scored", "### 1.4 One image vs. the dataset")),
    M(EXAMPLES_INTRO.replace("### 1.3 Seven test images", "### 1.5 Seven test images")),
    *[cell for k, x in enumerate(FIG_IMAGES) for cell in example_cells(k, *x)],
    M("""
## 2. Global leaderboard

One block per evaluation set, one table per setting inside it, rendered from
[`leaderboard.yaml`](leaderboard.yaml) by `scripts/make_leaderboard.py` (the same tables as
[`leaderboard.md`](leaderboard.md)). Published numbers are ranked in the table of their setting.

### 2.1 Full test (100 datasets, 14,446 images)
"""),
    C(lb_cells(0)),
    M(
        "Per-domain mAP and the distribution over the 100 datasets, chosen pipelines of each setting:"
    ),
    C("""viz.table([("SAM 3 alone (zero_shot)", "zs_sam3_all_test"),
           ("YOLOE-11-L alone (zero_shot)", "yoloe/yoloe_11l_all_test"),
           ("zs_eff (zero_shot)", "zs_eff_all_test"), ("zs_det3 (zero_shot)", "zs_det3_all_test"),
           ("zs_best (zero_shot)", "zs_best_all_test"),
           ("zsl_eff (zero_shot_llm_names)", "zsl_eff_all_test"),
           ("five (zero_shot_llm_names)", "zs_five_all_test"),
           ("top_tight (zero_shot_llm_names)", "zs_five_q122_4way_tight_all_test"),
           ("fs_bl (few_shot)", "fs_bl_0.7_all_test"),
           ("fs_top (few_shot_llm_names)", "fs_bl_five_all_test")])
viz.dist_curves([("SAM 3", "zs_sam3_all_test"), ("zs_det3", "zs_det3_all_test"),
                 ("zs_best", "zs_best_all_test"),
                 ("top_tight", "zs_five_q122_4way_tight_all_test"),
                 ("fs_top (10-shot)", "fs_bl_five_all_test")],
                "full test: per-dataset mAP, sorted")"""),
    M("""
### 2.2 Mini-test mt5 (500 images) and the 463 images Claude Opus 5.5 covered

Frontier MLLMs alone and fused with `five`, one call per image. Fusion weight W = weight of the
MLLM against `five`:5, chosen on dev10 (GLM and Mistral: default W 1).
"""),
    C(lb_cells(1)),
    C(lb_cells(2)),
    M("""
### 2.3 Mini-test mt2 (200 images) and the 183 images both Sonnet agent runs covered: agents v1
"""),
    C(lb_cells(3)),
    C(lb_cells(4)),
    M("""
### 2.4 Agent test10 (10 test images, one of each of 10 non-dev datasets): agents v3 / v4

Agent dev10 numbers and the 1-shot arms are in §4.3. The pipeline-builder agent (§4.4) has no
leaderboard row: a dev pilot on 3 datasets.
"""),
    C(lb_cells(5)),
    M("""
### 2.5 AP against the IoU threshold

mAP@[.50:.95] averages AP over t = 0.50…0.95; the curves show the whole range t = 0.05…0.95 on
the full test, with the same frozen matching. Two pipelines with the same mAP can differ: one
finds the objects but boxes them loosely (high AP at low t, steep fall), the other boxes tightly
what it finds. The ratio AP@0.9 / AP@0.5 measures box tightness.
"""),
    C("""viz.iou_curves(["sam3", "mmgdino_l", "zs_det3", "zs_best", "top_tight", "fs_top"],
               "Full test: AP and recall against the IoU threshold")
viz.iou_curves(["mllm_q122", "mllm_q122_tight", "mllm_ml4", "five", "top", "top_tight"],
               "Full test: MLLM boxes before and after SAM 3 tightening, and the fusions")"""),
    *section_cells("standard", STANDARD_RENUMBER),
    M("""
### 3.5 Training on labels: distilled student and 10-shot — [`p20_finetune`](../configs/pipelines/p20_finetune/)

**Distilled student** (`distilled_llm_names`). Teacher (`five` + Qwen3.5-122B boxes) on the
unlabelled `train` images → pseudo-labels with score ≥ τ → MM-GDINO-B fine-tuned per dataset,
without checkpoint selection. Dev τ 0.2 / 0.25 / 0.3 → 16.97 / 18.75 / **19.73**. Full test
**16.81** (+3.3 over MM-GDINO-B at the same 0.126 GPU-s per image), below `sam3_mx` (18.70): the
student inherits the teacher's conventions and mistakes and cannot learn a class the teacher never
finds.
"""),
    C("""viz.compare([("aquarium-combined", "test/61"), ("zebrasatasturias", "test/16")],
            ["MM-GDINO-B", "teacher", "student"])"""),
    M("""
**10-shot** (`few_shot`, fused in `p10_fusion`). MM-GDINO-B and -L fine-tuned per dataset on its
10-shot `train` split, checkpoint selected on its own 10-shot `valid` split (as FT-FSOD): 33.76 and
**34.52** (published fine-tuned MM-GDINO-L 33.6). Fused with each other (`fs_bl`): 39.38. Fused
with the zero-shot `five` (2:2:1, `fs_top`, setting `few_shot_llm_names` since `five` uses
rewritten names): **40.97** (published best 41.9). A verbatim-names few-shot fusion (`fs_bl` +
`zs_det3`) was not run (`logs/question.txt` Q8 g).
"""),
    C("""viz.compare([("dentalai", "test/121"), ("invoice-processing", "test/6")],
            ["five", "ft-B", "ft-L", "few-shot top"], show_labels=True, col_w=3.6)"""),
    *section_cells("agents", AGENTS_RENUMBER),
    *section_cells("builder", BUILDER_RENUMBER),
    M("""
## 5. Limits, efficiency, costs, caveats

### 5.1 What limits performance

Oracle studies apply one correction at a time to `five`'s own boxes and re-score with the official
protocol (`ovannot.rf100vl.analysis`, CPU):

| `five` on the full test | mAP |
|---|---:|
| as is | 21.56 |
| oracle labels (each matched box takes its ground-truth class) | 28.3 (+6.7) |
| oracle boxes (matched boxes snapped to the ground truth) | 35.0 (+13.5) |
| oracle scores (true positives 1, false positives 0) | **45.0 (+23.5)** |
| boxes + scores | 83.7 |
| all three | 89.1 |

1. **Ranking.** The right boxes are mostly found but buried under about 39 background false
   positives per ground-truth box. This is where MLLMs help: the fusions and the verifier work
   mainly by re-ranking, and the best agent v1 variant is a reviewer.
2. **Box extent / annotation conventions.** AP50 35.1 vs mAP 21.6. In 19 datasets the top boxes
   are more than twice the ground-truth size (whole car instead of the logo, bee instead of the
   mite); those datasets average 9.3 mAP vs 24.4. Zero-shot, a model cannot know the convention;
   this is what 10-shot fixes most. AP against the IoU threshold: §2.5.
3. **Naming.** Class AP of `five` by name type, zero-shot → 10-shot: numeric / code names (`L1-L2`,
   tooth numbers) **0.2** → 26.3; sibling names (`Ally Knight` / `Enemy Knight`) 9.7 → 40.6; other
   word names 19.9 → 38.4.
4. **Recall.** The union of zero-shot sources finds 86% of the boxes class-agnostic and 79% with
   the right class; lowest in Lab Imaging (50%) and Document (68%). Per-dataset mAP tracks
   same-class recall (Spearman 0.74), not object size (0.03).

Hardest domain: Lab Imaging (`five` 4.4, zero-shot top 9.5, 10-shot 25.5).
"""),
    C("""viz.show_png("results/analysis/oracles.png", 1400)
viz.show_png("results/analysis/name_types.png", 1200)"""),
    M("**Loose boxes** (coloured at IoU 0.75): the object is found, the box is not tight."),
    C("""viz.compare([("signatures", "test/2"), ("wildfire-smoke", "test/29")],
            ["five", "Sonnet", "Qwen 122B", "Qwen 122B tight"], thr=0.75)"""),
    M(
        "**Box convention**: the annotators box a part (pylon, meter digits, stomata) the detectors do not."
    ),
    C("""viz.compare([("electric-pylon-detection-in-rsi", "test/133"), ("water-meter", "test/31")],
            ["SAM 3", "five", "Sonnet", "few-shot top"])"""),
    M("**Naming**: code-like names; orange = right place, wrong class."),
    C("""viz.classes("ufba-425")
viz.compare([("mahjong", "test/191"), ("ufba-425", "test/38")], ["five", "Sonnet", "few-shot top"],
            show_labels=True, col_w=3.6)"""),
    M("""
### 5.2 Efficiency (full test, B200 GPU-seconds per image, batch 1, inference only)

| Pipeline | Setting | mAP | GPU-s/image |
|---|---|---:|---:|
| SAM 3 | `zero_shot` | 15.37 | 0.10 |
| YOLOE-11-L | `zero_shot` | 7.84 | 0.031 (A1, `logs/rf100vl/rfvl_a1_yoloe_gputime_192365.log`) |
| `zs_eff` (SAM 3 + YOLOE + Qwen3.5-9B boxes) | `zero_shot` | 18.97 | about 0.25 (A1, §3.3) |
| `sam3_mx` | `zero_shot_llm_names` | 18.70 | 0.15 |
| `zsl_eff` (`sam3_mx` + Qwen3.5-9B boxes) | `zero_shot_llm_names` | 20.68 | about 0.27 (A1, §3.3) |
| distilled MM-GDINO-B | `distilled_llm_names` | 16.81 | 0.13 |
| `five` | `zero_shot_llm_names` | 21.56 | 0.84 |
| `five` + verifier + Qwen3.5-122B boxes | `zero_shot_llm_names` | 25.08 | 2.02 |

GPU-s from `metrics/efficiency.json` except where a source is named (the new variants are not in it
yet). Mistral Large 4 adds about $0.0045 per image through the API (and sends the images to it);
GLM 5.3 flash about $0.0012. `zs_best` and `top_tight` use both.
"""),
    C('viz.show_png("results/analysis/efficiency.png", 1300)'),
    M("""
### 5.3 Costs (since 2026-11-19, `bash scripts/budget.sh` on 2026-12-04; before: 116.4 GPU-h from 2026-10-31 to 11-03)

| Resource | Used | Cap |
|---|---:|---:|
| B200 GPU-hours (`rfvl_*` jobs) | 106.43 over 145 jobs | 200 |
| Paid API (Mistral key: Mistral Large 4, GLM 5.3) | $88.95 | $200 |
| Claude subscription (logged calls) | Opus 5.5 540 calls, 6.46M tokens in (incl. cache) / 0.39M out; Sonnet 5.5 1,209 calls, 8.48M / 0.61M | owner's call |
| OpenAI subscription | GPT-5.6 660 calls, 49.91M in; GPT-6.2-astra 4 logged calls, 3.30M in | usage limit |

The pipeline-builder sessions (§4.4) report their own token use there (about 1.4M tokens in per
session). Since 2026-12-04 no run may call an Anthropic model until the owner decides how to spend
the remaining tokens.

### 5.4 Caveats, dropped ideas, open items

- **The dev set has sparse labels.** The `valid` split of the HF mirror is itself a 10-shot sample:
  1.5 boxes per image, against 8.4 on test, with objects left unlabelled. On dev, a pipeline is
  penalised for every unlabelled object it finds, so dev-tuned choices may favour conservative
  outputs (`logs/question.txt` Q5). This is why the ablations of §3.3 confirm every kept component on
  the 95 held-out test datasets.
- **The 15.7 baseline.** The published zero-shot reference is named MM-Grounding-DINO-L,
  GroundingDINO or gDino-T depending on the source; our MM-GDINO-L run (15.86) matches the number,
  not necessarily the model. Not settled.
- **Partial coverage.** Claude (owner's order) and the GPT agent (usage limit) ran on mini-test
  subsets; they are compared only on the same images (463 Opus images on mt5, 183 Sonnet-agent
  images on mt2). "Sonnet alone > `five`" holds on mt5 and mt2 but was not checked on the full test.
- **Agents v4.** Pending, not run: GPT-6.2-astra 1-shot on test10, Qwen3.5-122B v4 (no GPU node
  free), Opus v4 on mt2 (owner's rule). Ten images only.
- **Pipeline builder.** 2 of the 5 dev sessions failed on the usage limit (0 tokens, not scored);
  the test phase (20 datasets, about 28M tokens) waits for the owner (`logs/question.txt` Q-A2-2).
- **Archived variants.** Variants removed from `variants.yaml` by the ablation stay reproducible
  from `configs/pipelines/p10_fusion/variants_archive.yaml`; leaderboard rows naming them are checked
  against both files.
- **`top` recomputed.** The stored `top` was 27.68; recomputed from the cached boxes it is 27.81
  (`metrics/zs_top_q122_4way_stale1121_*` keeps the old numbers). **`top_tight`**: its dev runs
  (27.30) were never logged at the time; both were recomputed and match.
- **Not run** (`logs/question.txt` Q8 addendum): a judge in the verbatim setting; a verbatim-names
  few-shot fusion.
- **Dropped** (code in git tag `pre-reorg-2026-11-26`): 2×2 tiling of dense images (+0.35 on mt5),
  an MLLM set-verifier of `five`'s candidates, MLLM-guided re-scoring (−1.25 on test), the open
  Qwen agent v1 (below `five`).
- **Open leads.** Tightening every source before fusing; the 10-shot verifier (Qwen3.6-35B, +1.3
  on dev, test run on 25/100 datasets); dataset-agnostic hints on box conventions for agents.

### 5.5 Where things are

| What | Path |
|---|---|
| Ranked tables | [`leaderboard.md`](leaderboard.md) (from [`leaderboard.yaml`](leaderboard.yaml)) |
| Every results JSON | [`metrics/`](metrics/) (`A/`, `B/`, `C/` = per-workstream subsets, `ablation/`, `yoloe/`) |
| Analyses (oracles, mini-test validity, IoU curves, failures) | [`analysis/`](analysis/) |
| Detailed notebooks with images | [`notebooks/`](notebooks/) |
| Pipelines (README + recipe) | [`../configs/pipelines/`](../configs/pipelines/) |
| Code | `src/ovannot/rf100vl/` (`python -m ovannot.rf100vl.recipe <pipeline>`) |
| Report sections of this round | `scripts/report_sections/{standard,agents,builder}.py` |
| Prompts, lists, LLM names | `configs/rf100vl/` |
| Cached predictions (git-ignored) | `cache/rf100vl/` |
| API / subscription usage | [`usage/`](usage/) |
"""),
]


# ============================================================================ 01 detectors
NB["01_detectors_fusions"] = [
    M("""
# Detectors and detector fusions: SAM 3, MM-GDINO, `sam3_mx`, `eff3`, `five`

Text: [`../REPORT_FULL.ipynb`](../REPORT_FULL.ipynb). Pipeline: [`p10_fusion`](../../configs/pipelines/p10_fusion/) (`sam3_mx`, `eff3`, `five`).

- **SAM 3** (`facebook/sam3`): one text query per raw class name; each box takes its query's class.
- **MM-GDINO-L / -B**: the caption `"name1. name2. ..."`.
- **`sam3_mx`**: Mistral Large 4 rewrites each class name into up to 3 visual noun phrases (one
  call per dataset, sees only the list of names); SAM 3 is prompted with every phrase; self-WBF.
- **WBF** (`ovannot.rf100vl.fusion`): IoU 0.7, equal weights, box = score-weighted mean, score = mean
  over sources of each source's best score in the cluster (a box seen by one source is down-ranked).
  `eff3` = SAM 3 + `sam3_mx` + MM-GDINO-B; `five` = SAM 3 + MM-GDINO-L + MM-GDINO-B + `sam3_mx` +
  `mmgdino_l_mx`.
"""),
    HEAD,
    M("## 1. The name-expansion prompt (verbatim) and examples"),
    C('viz.prompt_const("src/ovannot/rf100vl/names.py", "PROMPT")'),
    C("""for d in ["ufba-425", "paper-parts", "2024-frc"]:
    viz.name_expansions(d, k=6)"""),
    M("## 2. Calibration on dev (472 valid images of 5 dev datasets): how `five` was built"),
    C("""viz.ladder([
    ("SAM 3", "zs_sam3_dev_valid"), ("MM-GDINO-L", "zs_mmgdino_l_dev_valid"),
    ("WBF SAM 3 + MM-GDINO-L (IoU 0.7)", "fz_dev_wbf_0.7_0.0_dev_valid"),
    ("three raw sources (+ MM-GDINO-B)", "fz_three_dev_valid"),
    ("sam3_mx (expanded names)", "zs_sam3_mx_dev_valid"),
    ("three_mx", "fz_three_mx_dev_valid"), ("eff3", "zs_eff3_dev_valid"),
    ("five", "fz_five_dev_valid"),
], "dev mAP (tuning set)")"""),
    M("## 3. Full test"),
    C("""viz.table([("SAM 3", "zs_sam3_all_test"), ("MM-GDINO-L", "zs_mmgdino_l_all_test"),
           ("MM-GDINO-B", "zs_mmgdino_b_all_test"), ("sam3_mx", "zs_sam3_mx_all_test"),
           ("eff3", "zs_eff3_all_test"), ("five", "zs_five_all_test")])"""),
    C("""viz.domain_bars([("SAM 3", "zs_sam3_all_test"), ("MM-GDINO-L", "zs_mmgdino_l_all_test"),
                 ("sam3_mx", "zs_sam3_mx_all_test"), ("eff3", "zs_eff3_all_test"),
                 ("five", "zs_five_all_test")], "full test, per domain")"""),
    C('viz.scatter("zs_sam3_all_test", "zs_five_all_test", "SAM 3", "five")'),
    C('viz.delta_bars("zs_sam3_all_test", "zs_sam3_mx_all_test", "SAM 3", "sam3_mx", k=8)'),
    M("## 4. Predictions on test images"),
    C(f"""viz.compare({FIG_IMAGES[:4]!r},
            ["SAM 3", "MM-GDINO-L", "sam3_mx", "eff3", "five"])"""),
    M("""
## 5. Failure modes of the detectors

**Box extent / convention.** The dataset boxes a part or a specific extent; the detectors box the
whole thing or the surroundings. Below: the water-meter digits (`five` boxes the whole dial) and
electric pylons (the size ratio is top-10 box size over ground-truth size on these images).
"""),
    C("""imgs = [("water-meter", "test/31"), ("electric-pylon-detection-in-rsi", "test/5")]
viz.compare(imgs, ["SAM 3", "MM-GDINO-L", "sam3_mx", "five"])
for d, i in imgs:
    print(d, {p: round(viz.size_ratio(p, d, viz.mt()[d]), 2) for p in ["SAM 3", "five"]})"""),
    M("""
**Naming.** Code-like names (tooth numbers in `ufba-425`, tile names in `mahjong`) give the
detector no visual meaning: boxes are found (orange = right place, wrong class) but mislabelled.
"""),
    C("""viz.classes("ufba-425", 32); viz.classes("mahjong", 34)
viz.compare([("ufba-425", "test/38"), ("mahjong", "test/191")], ["SAM 3", "sam3_mx", "five"],
            show_labels=True, col_w=3.6)"""),
    M("""
**Hopeless datasets.** Medical / x-ray datasets where nothing useful is found (canalstenosis is 0
even with oracles). More in `07_failure_modes.ipynb`.
"""),
    C("""viz.compare([("canalstenosis", "test/15"), ("xray", "test/61")], ["SAM 3", "five"],
            show_labels=True)
viz.ds_table(["canalstenosis", "xray", "nih-xray", "l10ul502", "jellyfish", "train"],
             [("SAM 3", "zs_sam3_all_test"), ("five", "zs_five_all_test"),
              ("10-shot", "fs_bl_five_all_test")])"""),
    *PENDING,
]

# ============================================================================ 02 MLLM alone
NB["02_mllm_alone"] = [
    M("""
# MLLM alone: one call per image (Claude Sonnet / Opus 5.5, GPT-5.6, GLM 5.3, Mistral L4, Qwen)

Text: [`../REPORT_FULL.ipynb`](../REPORT_FULL.ipynb). Pipeline: [`p10_fusion`](../../configs/pipelines/p10_fusion/) (sources `mllm_*`).

For each image, one call with the image and the frozen prompt below; the model answers a JSON list
of boxes with a label from the class list and a self-reported confidence. The JSON is parsed,
coordinates mapped back to original pixels, a box without score gets 1.0, a tiny decreasing offset
by answer order breaks ties, and a label not in the class list is **dropped**. No tools, no dataset
name, no other images.
"""),
    HEAD,
    M("## 1. Prompt (verbatim, frozen before the mini-test)"),
    C("""for k in ["user", "coords", "claude_system", "codex_prefix"]:
    viz.prompt_file("configs/rf100vl/prompts/mllm_detect_v1.json", k)"""),
    M("""
`{names}` = the raw class names joined by `", "` inside one quoted string — the cause of the
prompt bug in §5. Coordinates: pixel for Claude / GPT / GLM, `rel1000_explicit` for Mistral L4,
native 0–1000 for Qwen (chosen on dev10).

## 2. Calibration on dev10 (2 images × 5 dev datasets): coordinate format
"""),
    C("""viz.table([("SAM 3", "B/B_sam3_B_dev10_dev_valid"), ("five", "B/B_five_B_dev10_dev_valid"),
           ("Sonnet pixel", "B/B_sonnet_pixel_B_dev10_dev_valid"),
           ("Sonnet rel1000", "B/B_sonnet_rel1000_B_dev10_dev_valid"),
           ("Opus pixel", "B/B_opus_pixel_B_dev10_dev_valid"),
           ("GPT pixel", "B/B_gpt_pixel_B_dev10_dev_valid"),
           ("GPT rel1000", "B/B_gpt_rel1000_B_dev10_dev_valid"),
           ("GLM low effort", "B/B_glmf_low_B_dev10_dev_valid"),
           ("GLM high effort", "B/B_glmf_high_B_dev10_dev_valid")], domains=False, dist=False)"""),
    M("""
(The files are named `B_dev10` but hold 10 valid images per dev dataset, 50 images; REPORT_FULL
calls this set dev10. Numbers on such a small set are noisy.)

## 3. Mini-test mt5 (500 images)
"""),
    C("""viz.table([("SAM 3", "B/B_ref_sam3_mt5_all_test"), ("five", "B/B_ref_five_mt5_all_test"),
           ("Sonnet 5.5", "B/B_sonnet_mt5_all_test"), ("GPT-5.6", "B/B_gpt_mt5_all_test"),
           ("GLM 5.3 flash", "B/B_glmf_mt5_all_test"), ("Mistral Large 4", "B/B_ml4_mt5_all_test"),
           ("Qwen3-VL-30B", "B/B_q3vl30_mt5_all_test"), ("Qwen3.5-122B", "B/q122_mt5_all_test"),
           ("Qwen3.5-9B", "B/q9_mt5_all_test")])"""),
    C("""viz.domain_bars([("five", "B/B_ref_five_mt5_all_test"), ("Sonnet", "B/B_sonnet_mt5_all_test"),
                 ("GPT-5.6", "B/B_gpt_mt5_all_test"), ("GLM 5.3f", "B/B_glmf_mt5_all_test"),
                 ("Mistral L4", "B/B_ml4_mt5_all_test"), ("Qwen 122B", "B/q122_mt5_all_test")],
                "mt5, per domain (MLLM alone)")"""),
    C(
        'viz.scatter("B/B_ref_five_mt5_all_test", "B/B_sonnet_mt5_all_test", "five (mt5)", "Sonnet alone (mt5)")'
    ),
    M(
        "**Claude Opus 5.5** (stopped by the owner at 463 of the 500 mt5 images): same-image comparison."
    ),
    C("""viz.table([("five (463 img)", "B/B_ref_five_B_opus_done_mt5_all_test"),
           ("Sonnet (463 img)", "B/B_sonnet_B_opus_done_mt5_all_test"),
           ("Opus (463 img)", "B/B_opus_B_opus_done_mt5_all_test")], domains=True)"""),
    M("**Full test** (only the open Qwen models were run on all 14,446 images)."),
    C("""viz.table([("SAM 3", "zs_sam3_all_test"), ("Qwen3.5-122B alone", "zs_mllm_q122_all_test"),
           ("Qwen3.5-9B alone", "zs_mllm_q9_all_test")])
viz.scatter("zs_sam3_all_test", "zs_mllm_q122_all_test", "SAM 3", "Qwen 122B alone (full test)")"""),
    M("## 4. Predictions on test images (every MLLM, same images)"),
    C(f"""viz.compare({FIG_IMAGES[:4]!r},
            ["Sonnet", "Opus", "GPT-5.6", "GLM 5.3f", "Mistral L4", "Qwen 122B"])"""),
    C(f"""viz.compare({FIG_IMAGES[4:]!r},
            ["Sonnet", "Opus", "GPT-5.6", "GLM 5.3f", "Mistral L4", "Qwen 122B"])"""),
    M("""
## 5. Failure modes

**Loose boxes.** MLLM boxes are estimated by eye: AP50 is far above mAP (Sonnet 47.5 vs 29.7 on
mt5). Coloured at IoU 0.75 below (blue = TP at 0.75); titles give TP counts at 0.5 and 0.75 and
the mean IoU of the 0.5 matches.
"""),
    C("""viz.compare([("signatures", "test/2"), ("wildfire-smoke", "test/29"), ("grapes-5", "test/21")],
            ["five", "Sonnet", "GPT-5.6", "Mistral L4"], thr=0.75)"""),
    M("""
**Few boxes on dense images.** One answer per image caps how many objects an MLLM lists; on the
densest quarter of the datasets Sonnet misses 57% of the ground truth.
"""),
    C("""viz.compare([("football-player-detection", "test/71"), ("uavdet-small", "test/27"),
              ("gwhd2021", "test/455")],
            ["five", "Sonnet", "Opus", "Qwen 122B"])"""),
    M("""
**Prompt-format bug.** The names are sent as one quoted string (`'peix, taca'`); on some datasets
the model answers that whole string as the label, which is not in the class list, so every box is
dropped. Raw answers vs parsed boxes:
"""),
    C("""viz.raw_answers("Sonnet", "peixos-fish", ["test/97", "test/55"], 260)
viz.raw_answers("Mistral L4", "orgharvest", ["test/10"], 260)
viz.ds_table(["peixos-fish", "orgharvest", "train", "stomata-cells", "water-meter"],
             [("Sonnet", "B/B_sonnet_mt5_all_test"), ("GPT", "B/B_gpt_mt5_all_test"),
              ("Mistral L4", "B/B_ml4_mt5_all_test"), ("Qwen3-VL-30B", "B/B_q3vl30_mt5_all_test"),
              ("five", "B/B_ref_five_mt5_all_test")])"""),
    M("""
**Where MLLMs win: naming and conventions.** They read the class names and the image together:
mahjong tiles, water-meter digits (`five` boxes the dial).
"""),
    C("""viz.compare([("mahjong", "test/191"), ("water-meter", "test/31")],
            ["five", "Sonnet", "Opus", "Mistral L4"], show_labels=True, col_w=3.4)"""),
    *PENDING,
]

# ============================================================================ 03 five + MLLM
NB["03_five_plus_mllm"] = [
    M("""
# `five` + MLLM boxes (WBF)

Text: [`../REPORT_FULL.ipynb`](../REPORT_FULL.ipynb). Pipeline: [`p10_fusion`](../../configs/pipelines/p10_fusion/) (`five_q122`, `five_4way`, ...).

`fuse.py --src fused/five:5 --src proposals/mllm_<tag>:W --iou 0.7`: the MLLM's self-reported
confidence becomes its source score; boxes the MLLM agrees with move up, boxes only the MLLM found
enter with a reduced score. W chosen on dev (dev10 for the subscription models, full dev for Qwen).
This is the best zero-shot pipeline on the full test (`five` + Qwen3.5-122B, 24.14) and on mt5
(`five` + Sonnet, 35.88).
"""),
    HEAD,
    M("## 1. Calibration of W on dev10 (50 valid images)"),
    C("""import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(5, 3))
for m, ws in [("sonnet", [1, 2, 5, 10]), ("opus", [1, 2, 5]), ("gpt", [1, 2, 5, 10])]:
    v = [viz.res(f"B/B_five_{m}_pixel_w{w}_B_dev10_dev_valid")["summary"]["mAP"] for w in ws]
    ax.plot(ws, v, "o-", label=m)
ax.axhline(viz.res("B/B_five_B_dev10_dev_valid")["summary"]["mAP"], color="k", ls="--", label="five alone")
ax.set_xscale("log"); ax.set_xticks([1, 2, 5, 10], ["1", "2", "5", "10"])
ax.set_xlabel("W (weight of the MLLM source; five = 5)"); ax.set_ylabel("dev10 mAP"); ax.legend(); plt.show()"""),
    M("## 2. Full test"),
    C("""viz.table([("five", "zs_five_all_test"), ("Qwen 122B alone", "zs_mllm_q122_all_test"),
           ("five + Qwen 122B (W 1)", "zs_five_mllmq122_all_test"),
           ("eff3", "zs_eff3_all_test"), ("eff3 + Qwen 9B (W 1)", "zs_eff3_mllmq9_all_test")])"""),
    C('viz.scatter("zs_five_all_test", "zs_five_mllmq122_all_test", "five", "five + Qwen 122B")'),
    C(
        'viz.delta_bars("zs_five_all_test", "zs_five_mllmq122_all_test", "five", "five + Qwen 122B", k=8)'
    ),
    M("## 3. Mini-test mt5: every MLLM fused with `five`"),
    C("""viz.table([("five", "B/B_ref_five_mt5_all_test"),
           ("five + Sonnet (W 5)", "B/five+B_sonnet_w5_mt5_all_test"),
           ("five + Sonnet (W 1)", "B/five+B_sonnet_w1_mt5_all_test"),
           ("five + GPT (W 1)", "B/five+B_gpt_w1_mt5_all_test"),
           ("five + GPT (W 5)", "B/five+B_gpt_w5_mt5_all_test"),
           ("five + GLM (W 1)", "B/five+B_glmf_w1_mt5_all_test"),
           ("five + Mistral L4 (W 1)", "B/five+B_ml4_w1_mt5_all_test"),
           ("five + Qwen3-VL-30B (W 1)", "B/five+B_q3vl30_w1_mt5_all_test"),
           ("five + Qwen 122B (W 1)", "B/five+q122_w1_mt5_all_test"),
           ("five + Qwen 9B (W 1)", "B/five+q9_w1_mt5_all_test")])
viz.table([("five (463 img)", "B/B_ref_five_B_opus_done_mt5_all_test"),
           ("five + Sonnet W 5 (463 img)", "B/five+B_sonnet_w5_B_opus_done_mt5_all_test"),
           ("five + Opus W 5 (463 img)", "B/five+B_opus_w5_B_opus_done_mt5_all_test")])"""),
    C("""viz.domain_bars([("five", "B/B_ref_five_mt5_all_test"),
                 ("+ Sonnet", "B/five+B_sonnet_w5_mt5_all_test"),
                 ("+ Mistral L4", "B/five+B_ml4_w1_mt5_all_test"),
                 ("+ GPT", "B/five+B_gpt_w1_mt5_all_test"),
                 ("+ Qwen 122B", "B/five+q122_w1_mt5_all_test")], "mt5: five and five + MLLM")
viz.scatter("B/B_ref_five_mt5_all_test", "B/five+B_sonnet_w5_mt5_all_test", "five (mt5)", "five + Sonnet (mt5)")"""),
    M("## 4. Predictions on test images: detector, MLLM, fusion"),
    C(f"""viz.compare({FIG_IMAGES[:4]!r},
            ["five", "Sonnet", "five+Sonnet", "Mistral L4", "five+Mistral", "five+Qwen122B"])"""),
    C(f"""viz.compare({FIG_IMAGES[4:]!r},
            ["five", "Sonnet", "five+Sonnet", "Mistral L4", "five+Mistral", "five+Qwen122B"])"""),
    M("""
## 5. What the fusion fixes and what it does not

The fusion keeps `five`'s recall and borrows part of the MLLM's ranking (on mt5, AP50 42.4 →
56.2 with Sonnet). It cannot fix what both sources get wrong: the box convention when the MLLM
boxes the wrong extent too, hopeless medical images, and a weak MLLM at too high a weight (GPT at
W 5 loses on Aerial). Below: the MLLM's few confident boxes lift the right `five` boxes (water
meter, mahjong); on a hopeless image nothing changes.
"""),
    C("""viz.compare([("water-meter", "test/31"), ("mahjong", "test/191"), ("canalstenosis", "test/15")],
            ["five", "Sonnet", "five+Sonnet", "five+GPT"], show_labels=True, col_w=3.3)"""),
    M("""
## 6. Round 2 (workstream B, 2026-11-21): prompt v2 and several cheap MLLM sources

- **Prompt v2** (`configs/rf100vl/prompts/mllm_detect_v2.json`): v1 with the class names sent as a JSON
  list (`["peix", "taca"]`) instead of one quoted joined string, and "Use exactly one of the
  category names of this list". Fixes the prompt bug (§5 of `02_mllm_alone`).
- **Mistral L4 `--effort low`** (it is a reasoning model on the API): +1.4 dev, about 2× faster,
  fewer empty answers. **`--lenient` parse**: exact label, then singular/plural, then the unique
  class name contained in the label.
- **Multi-source WBF** (IoU 0.7, weights frozen on full dev): `five`:5 + Qwen 122B:1 + ML4 v2:1 +
  GLM v2:1 = **27.35 on the full test**, the new best zero-shot pipeline (was 24.14).
- Dropped: 2×2 tiling (+0.35 mt5), MLLM set-verifier (+1.2 dev50, nothing once MLLM boxes are
  fused), MLLM-guided re-scoring of `five` (+0.9 dev, −1.25 test).
"""),
    C("""viz.table([("five", "zs_five_all_test"), ("five + Qwen 122B (round 1 best)", "zs_five_mllmq122_all_test"),
           ("Mistral L4 v2 alone", "zs_mllm_ml4v2_all_test"), ("GLM 5.3f v2 alone", "zs_mllm_glmv2_all_test"),
           ("five + ML4 v2 (5:1)", "zs_five_mllmml4v2_all_test"),
           ("five + Q122 + ML4 v2 (5:1:1)", "zs_five_q122_ml4v2_all_test"),
           ("five + Q122 + ML4 v2 + GLM v2 (5:1:1:1)", "zs_five_q122_ml4v2_glmv2_all_test")])
viz.table([("five (mt5)", "B/B_ref_five_mt5_all_test"), ("five + Sonnet v1 (W 5)", "B/five+B_sonnet_w5_mt5_all_test"),
           ("Sonnet v2 alone", "B/B2_sonnet_v2_mt5_all_test"), ("five + Sonnet v2 (W 5)", "B/B2_five_sonnetv2_w5_mt5_all_test"),
           ("five + Sonnet v2 + ML4 v2 (5:5:1)", "B/B2_five_sonnetv2_ml4_mt5_all_test"),
           ("five + Q122 + ML4 v2 + GLM v2 (mt5)", "zs_five_q122_ml4v2_glmv2_mt5_all_test")])"""),
    C("""viz.scatter("zs_five_mllmq122_all_test", "zs_five_q122_ml4v2_glmv2_all_test", "five + Qwen 122B", "4-source best")
viz.delta_bars("zs_five_all_test", "zs_five_q122_ml4v2_glmv2_all_test", "five", "4-source best", k=8)"""),
    C(f"""viz.compare({FIG_IMAGES[:4]!r},
            ["five", "five+Qwen122B", "ML4 v2", "GLM v2", "4-source best", "five+Sonv2+ML4"])"""),
    M("""
**Prompt bug, v1 vs v2.** With v1 the models answered the joined string (`"peix, taca"`) as a
label and every box was dropped; with v2 they answer real class names. mt5: Sonnet peixos-fish
0 → 27.3, orgharvest 0 → 10.8.
"""),
    C("""viz.raw_answers("Sonnet", "peixos-fish", ["test/97"], 200)
viz.raw_answers("Sonnet v2", "peixos-fish", ["test/97"], 200)
viz.compare([("peixos-fish", "test/97"), ("orgharvest", "test/10")],
            ["Sonnet", "Sonnet v2", "Mistral L4", "ML4 v2", "4-source best"], show_labels=True, col_w=3.2)
viz.ds_table(["peixos-fish", "orgharvest", "train", "stomata-cells", "water-meter"],
             [("Sonnet v1", "B/B_sonnet_mt5_all_test"), ("Sonnet v2", "B/B2_sonnet_v2_mt5_all_test"),
              ("ML4 v1", "B/B_ml4_mt5_all_test"), ("ML4 v2", "B/B2_ml4_v2low_mt5_all_test")])"""),
    *PENDING,
]

# ============================================================================ 04 verifier
NB["04_verifier"] = [
    M("""
# `five` + Qwen3.5-122B crop verifier (re-scoring)

Text: [`../REPORT_FULL.ipynb`](../REPORT_FULL.ipynb). Pipeline: [`p10_fusion`](../../configs/pipelines/p10_fusion/) (`five_judged`, `top`).

1. For the top 30 boxes of each image, Qwen3.5-122B sees a crop around the box with the box drawn
   in red and answers yes/no to the question below (`{desc}` = the Mistral-expanded phrases).
2. P(yes) comes from the first-token logprobs.
3. New score = s^0.75 · p^0.25; boxes beyond the top 30 get p_rest = 0.05 (α and p_rest tuned on dev).

**Results:** dev 20.35 → 24.35 (+4.0); full test 21.56 → **23.20** (+1.64, `zs_top_q122_all_test`).
On the 4-source MLLM fusion, re-scoring `five` first: 27.35 → **27.81** (`p10_fusion:top`); with
the MLLM boxes tightened by SAM 3 first, 28.21 (`p10_fusion:top_tight`, the zero-shot best). The test run needed many restarts (vLLM engine deaths); every dataset now has
clean P(yes). The images below re-compute the re-scoring from the cached P(yes) (no model call).
"""),
    HEAD,
    M("## 1. Prompt (verbatim, `src/ovannot/rf100vl/verify.py`)"),
    C('viz.prompt_const("src/ovannot/rf100vl/verify.py", "QUESTION_DESC")'),
    M("## 2. Dev results (472 valid images)"),
    C("""viz.table([("five", "fz_five_dev_valid"), ("five + 122B verifier", "zs_top_q122_dev_valid"),
           ("verifier + Qwen 122B boxes (W 1)", "B_top_plus_q122_dev_valid"),
           ("five + Qwen 122B boxes (W 1), no verifier", "B_five_plus_q122_dev_valid")],
          dist=False)"""),
    M("""
## 3. What the verifier sees as true and false (test, mt5 images of the 72 verified datasets)

P(yes) of `five`'s top-30 boxes, split by whether the box is a true positive at IoU 0.5. Diagnostic
only (computed here from the caches, not a reported metric).
"""),
    C("""import numpy as np, matplotlib.pyplot as plt
tp, fp = [], []
for d, ims in viz.mt("mt5").items():
    for i in ims:
        r = viz.pred("five+verifier", d, i)
        if r is None:
            continue
        g, gl = viz.gt(d, i)
        k = min(30, len(r["boxes"]))
        st = viz.match(np.array(r["boxes"][:k]), np.array(r["labels"][:k]), g, gl)
        for s, p in zip(st, r["p_yes"][:k]):
            if p is not None:
                (tp if s == "tp" else fp).append(p)
fig, ax = plt.subplots(figsize=(6, 3))
ax.hist([tp, fp], bins=20, label=[f"true positive (n={len(tp)})", f"false positive / wrong class (n={len(fp)})"],
        density=True)
ax.set_xlabel("verifier P(yes)"); ax.legend(); plt.show()"""),
    M("## 4. Before / after re-scoring on test images (top-N boxes, labels with the new score)"),
    C("""imgs = [("aquarium-combined", "test/61"), ("zebrasatasturias", "test/16"),
        ("aircraft-turnaround-dataset", "test/6"), ("deepfruits", "test/10")]
imgs = [x for x in imgs if viz.pred("five+verifier", *x)]
viz.compare(imgs, ["five", "five+verifier"], show_labels=True, col_w=3.6)"""),
    M("""
## 5. Failure modes

- The verifier only re-ranks the top 30: what `five` ranks lower stays buried.
- A crop yes/no question cannot fix box extent (the box is judged, not refined) or code-like names
  (`"11"` in ufba-425: the description helps only if the name expansion is right).
- Engineering: vLLM tensor-parallel engine deaths made the first test run silently neutral
  (84% of P(yes) = 0.5, 2026-11-02); fixed by failing loudly and resuming per image.
"""),
    C("""imgs = [x for x in [("ufba-425", "test/38"), ("water-meter", "test/31")] if viz.pred("five+verifier", *x)]
if imgs:
    viz.compare(imgs, ["five", "five+verifier"], show_labels=True, col_w=3.6)
else:
    viz.md("(no cached verifier answer for these images)")"""),
    *PENDING,
]

# ============================================================================ 05 agents
NB["05_agents"] = [
    M("""
# Agents: sandboxed model + SAM 3 tools (C1 from scratch, C2 reviewer of `five`)

Text: [`../REPORT_FULL.ipynb`](../REPORT_FULL.ipynb). Pipeline: [`p30_agent`](../../configs/pipelines/p30_agent/).

Per image, the harness makes a session directory holding only the image, the class names and the
address of a SAM 3 server; runs the agent (Claude Sonnet 5.5 via `claude -p`, GPT-5.6 via
`codex exec`, or Qwen3.6-35B-A3B in our own loop) with an MCP server as its only tools
(`detect`, `zoom`, `show_boxes`, `submit`); audits the transcript; maps the submission back to
pixels. **C2** also gets `five`'s top-40 candidates and its submission is merged with `five`'s
other boxes (left-out shown candidates × 0.3, never-shown boxes × 0.1).
"""),
    HEAD,
    M("## 1. Prompts (verbatim)"),
    C("""for f in ["system_v2.md", "user_v1.txt", "system_c2_v1.md", "user_c2_v1.txt"]:
    viz.prompt_file(f"configs/rf100vl/agent/prompts/{f}")"""),
    M("## 2. Results (each block on exactly the same images)"),
    C("""viz.table([
    ("SAM 3", "agentC_sam3_mt2sonnet_all_test"), ("five", "agentC_five_mt2sonnet_all_test"),
    ("Sonnet one call (MLLM alone)", "B/B_sonnet_mt2_all_test"),
    ("Sonnet agent C1", "agentC_c1_sonnet_mt2_mt2sonnet_all_test"),
    ("Sonnet agent C2 merged", "agentC_c2_sonnet_mt2_m0.3_0.1_mt2sonnet_all_test")], domains=False)
viz.md("(the Sonnet one-call row is on all 200 mt2 images, the others on the agent's 187)")
viz.table([
    ("SAM 3", "agent_gptsub_sam3_mt2gpt_all_test"), ("five", "agent_gptsub_five_mt2gpt_all_test"),
    ("GPT C1", "agent_gptsub_c1_gpt_mt2_mt2gpt_all_test"),
    ("GPT C2 raw", "agent_gptsub_c2_gpt_mt2_mt2gpt_all_test"),
    ("GPT C2 merged", "agent_gptsub_c2_gpt_mt2_m0.3_0.1_mt2gpt_all_test"),
    ("Sonnet C1 (same 56)", "agent_gptsub_c1_sonnet_mt2_mt2gpt_all_test"),
    ("Sonnet C2 merged (same 56)", "agent_gptsub_c2_sonnet_mt2_m0.3_0.1_mt2gpt_all_test")], domains=False)
viz.table([
    ("SAM 3 (mt5)", "B/B_ref_sam3_mt5_all_test"), ("five (mt5)", "B/B_ref_five_mt5_all_test"),
    ("Qwen C1t (mt5)", "agentC_q36_c1t_mt5_all_test"), ("Qwen C1t (mt2)", "agentC_q36_c1t_mt2_all_test"),
    ("SAM 3 (191 img)", "agentC_q36sub_sam3_mt5q36c2_all_test"),
    ("five (191 img)", "agentC_q36sub_five_mt5q36c2_all_test"),
    ("Qwen C1t (191 img)", "agentC_q36sub_q36_c1t_mt5_mt5q36c2_all_test"),
    ("Qwen C2 merged (191 img)", "agentC_q36sub_q36_c2_mt5_m0.3_0.1_mt5q36c2_all_test")], domains=False)"""),
    M("""
The GPT subset (56 images, 28 datasets) is far below the size at which differences are reliable.
## 3. Behaviour (from `records.jsonl`)
"""),
    C("""for p in ["Sonnet C1", "Sonnet C2", "GPT C1", "GPT C2", "Qwen C1t", "Qwen C2"]:
    print(f"{p:10s}", viz.agent_stats(p))"""),
    M("""
## 4. One image, three agents: transcript summaries and boxes

`electric-pylon-detection-in-rsi/test/133` (Aerial, a box-convention dataset). Each list is the
MCP server's log of the agent's tool calls (arguments truncated) and the first line of each result.
"""),
    C("""im = ("electric-pylon-detection-in-rsi", "test/133")
viz.classes(im[0])
for p in ["Sonnet C1", "GPT C1", "Qwen C1t"]:
    viz.agent_trace(p, *im)"""),
    C(
        """viz.compare([im], ["SAM 3", "five", "Sonnet C1", "GPT C1", "Qwen C1t", "Sonnet C2", "GPT C2"])"""
    ),
    M("## 5. Predictions on more test images"),
    C("""viz.compare([("aquarium-combined", "test/61"), ("activity-diagrams", "test/14"),
              ("deepfruits", "test/10"), ("aerial-airport", "test/30")],
            ["SAM 3", "five", "Sonnet C1", "Sonnet C2", "GPT C1", "GPT C2", "Qwen C1t"])"""),
    M("""
## 6. Failure modes

- **C1 keeps few boxes.** Sonnet C1 submits ~9 boxes per image and drops most SAM 3 boxes: good
  ranking, but recall 60% vs 75% for `five` (REPORT_FULL §7). Strong agents barely use their tools
  (Sonnet: ~1 detect, never zooms); GPT and Qwen zoom a lot without a clear gain.
- **The open agent sometimes never submits** (Qwen C1t: 14 of 500 images), e.g. below on
  `water-meter/test/31`, and emits about 10× more background boxes than the frontier MLLMs.
- **An agent adds little over a one-call fusion:** on the same 187 images, `five` + one Sonnet
  call (WBF) scores 38.6, the C2 reviewer 37.5, C1 35.6.
"""),
    C("""viz.agent_trace("Qwen C1t", "water-meter", "test/31")
viz.compare([("water-meter", "test/31"), ("uavdet-small", "test/27")],
            ["five", "Sonnet C1", "Sonnet C2", "Qwen C1t"])"""),
    *PENDING,
]

# ============================================================================ 06 distillation
NB["06_distillation"] = [
    M("""
# Distilled MM-GDINO-B student (zero-shot + unlabelled in-domain images)

Text: [`../REPORT_FULL.ipynb`](../REPORT_FULL.ipynb). Pipeline: [`p20_finetune`](../../configs/pipelines/p20_finetune/).

Separate setting: the **train images** of each dataset are used, never their labels.
1. Teacher = `five` + Qwen3.5-122B boxes (the best full-test pipeline), run on the train images.
2. Pseudo-labels = teacher boxes with score ≥ τ (`distill_labels.py`); τ = 0.3 chosen on dev.
3. Student = MM-GDINO-B fine-tuned per dataset on the pseudo-labels (`finetune_gdino.py
   --select none --bs 4 --steps 900 --budget 600`, last weights kept, no label-based selection).

**Status:** the 100 students (jobs 180008/9) were training when this notebook was built; only the
5 dev datasets are scored. Inference cost = MM-GDINO-B, 0.126 GPU-s/image.
"""),
    HEAD,
    M("## 1. Calibration of τ on dev (472 valid images)"),
    C("""viz.table([("MM-GDINO-B zero-shot", "zs_mmgdino_b_dev_valid"), ("eff3", "zs_eff3_dev_valid"),
           ("five", "fz_five_dev_valid"),
           ("student τ 0.2", "distill5q_t0.2_dev_valid"), ("student τ 0.25", "distill5q_t0.25_dev_valid"),
           ("student τ 0.3 (frozen)", "distill5q_t0.3_dev_valid"),
           ("earlier teacher (five + 122B verifier), τ 0.25", "distill_b_t0.25_dev_valid")],
          dist=False)"""),
    M("## 2. Pseudo-labels on train images (teacher boxes with score ≥ 0.3) vs the real labels"),
    C("""viz.compare([("2024-frc", "train/0"), ("paper-parts", "train/3"), ("into-the-vale", "train/5")],
            ["teacher", "pseudo-labels"], n=60)"""),
    M("""## 3. Student vs `eff3` / `five` on dev valid images

Three images where some pipeline finds objects, and one ufba-425 image (code-like tooth numbers) where none does."""),
    C("""dev = [("2024-frc", "valid/72"), ("apoce-aerial-photographs-for-object-detection-of-construction-equipment", "valid/35"),
       ("paper-parts", "valid/170"), ("ufba-425", "valid/99")]
dev = [x for x in dev if viz.pred("student", *x)]
viz.compare(dev, ["eff3", "five", "student"])"""),
    M("""
## 4. Failure modes

The student inherits the teacher's conventions and mistakes (loose boxes, code-name confusion) and
cannot learn a class the teacher never finds; a dataset with no pseudo-box keeps the zero-shot
weights.
"""),
    C("""viz.table([("MM-GDINO-B (init)", "zs_mmgdino_b_all_test"), ("student", "zs_distill5q_t0.3_all_test"),
           ("sam3_mx", "zs_sam3_mx_all_test"), ("teacher (five + Qwen 122B)", "zs_five_mllmq122_all_test")], dist=False)"""),
    *PENDING,
]

# ============================================================================ 07 failure atlas
NB["07_failure_modes"] = [
    M("""
# Failure modes across pipelines (atlas)

Text: [`../REPORT_FULL.ipynb`](../REPORT_FULL.ipynb) §7 (limits, oracles).
Every figure is drawn from cached predictions; no model call.
"""),
    HEAD,
    M("""
## 1. Detectors and MLLMs fail in opposite ways

`five` has the boxes but ranks them badly (recall 74% on mt5, ~109 background false positives per
ground-truth box). A frontier MLLM ranks well but proposes few, loose boxes (Sonnet 5.8 boxes per
image). Below: `five`'s top 40 boxes vs Sonnet's whole answer.
"""),
    C("""viz.compare([("aquarium-combined", "test/61"), ("zebrasatasturias", "test/16")],
            ["five", "Sonnet", "five+Sonnet"], n=40)"""),
    M("""
## 2. Loose boxes (MLLM vs detector)

Coloured at IoU 0.75. Where Sonnet loses most to `five`, the object is found but the box is loose:
football players (recall 94%, AP75 28.6 vs 87.6), signatures, grapes, wildfire smoke.
"""),
    C("""viz.compare([("signatures", "test/2"), ("wildfire-smoke", "test/29"), ("grapes-5", "test/21")],
            ["five", "Sonnet", "Opus", "Qwen 122B"], thr=0.75)
viz.ds_table(["football-player-detection", "signatures", "wildfire-smoke", "grapes-5"],
             [("five AP50", "B/B_ref_five_mt5_all_test"), ("Sonnet AP50", "B/B_sonnet_mt5_all_test")],
             key="AP50")
viz.ds_table(["football-player-detection", "signatures", "wildfire-smoke", "grapes-5"],
             [("five", "B/B_ref_five_mt5_all_test"), ("Sonnet", "B/B_sonnet_mt5_all_test")])"""),
    M("""
## 3. Wrong extent / box convention

`five`'s top boxes are 1.6× the ground-truth size on mt5 (MLLMs 1.0–1.3). In 19 datasets the top
boxes are more than twice the ground-truth size (full test); those datasets average 9.3 mAP.
"""),
    C("""imgs = [("electric-pylon-detection-in-rsi", "test/133"), ("water-meter", "test/31"),
        ("stomata-cells", "test/45")]
viz.compare(imgs, ["SAM 3", "five", "Sonnet", "five+Sonnet"])
for d, _ in imgs:
    print(d, "size ratio top-10/GT on mt5:",
          {p: round(viz.size_ratio(p, d, viz.mt("mt5")[d]), 2) for p in ["five", "Sonnet"]})
viz.ds_table([d for d, _ in imgs], [("five", "B/B_ref_five_mt5_all_test"), ("Sonnet", "B/B_sonnet_mt5_all_test"),
                                    ("five + Sonnet", "B/five+B_sonnet_w5_mt5_all_test")])"""),
    M("""
## 4. Naming failures (code names)

Code-like names score 0.2 class AP for `five` on the full test (10-shot: 26.3). Orange boxes are in
the right place with the wrong class.
"""),
    C("""viz.classes("mahjong"); viz.classes("ufba-425")
viz.name_expansions("ufba-425", k=4)
viz.compare([("mahjong", "test/191"), ("ufba-425", "test/38")], ["five", "Sonnet", "Opus"],
            show_labels=True, col_w=3.6)
viz.ds_table(["mahjong", "ufba-425", "actions"], [("five", "B/B_ref_five_mt5_all_test"),
             ("Sonnet", "B/B_sonnet_mt5_all_test"), ("Opus*", "B/B_opus_B_opus_done_mt5_all_test")])
viz.md("\\\\* Opus on its 463-image subset.")"""),
    M("""
## 5. Dense images

On the quarter of datasets with the most objects (~21 per image), Sonnet alone ties `five` and
misses 57% of the ground truth: one answer lists only so many boxes.
"""),
    C("""viz.compare([("football-player-detection", "test/71"), ("aerial-airport", "test/22"),
              ("recode-waste", "test/192")], ["five", "Sonnet", "GPT-5.6", "five+Sonnet"])"""),
    M("""
## 6. The prompt bug (peixos-fish / orgharvest)

The class names are joined into one quoted string; some models answer it as a single label, which
is dropped. Fix in workstream B (prompt v2, names as a JSON list).
"""),
    C("""viz.raw_answers("Sonnet", "peixos-fish", ["test/97"], 300)
viz.raw_answers("GPT-5.6", "orgharvest", ["test/10"], 300)
viz.compare([("peixos-fish", "test/97"), ("orgharvest", "test/10")],
            ["five", "Sonnet", "GPT-5.6", "five+Sonnet"])"""),
    M("""
## 7. Agent behaviour

Sonnet C1 makes ~1 detect call, never zooms, and keeps few boxes; GPT zooms a lot. Same image,
both transcripts (tool log of the MCP server) and the boxes.
"""),
    C("""im = ("deepfruits", "test/10")
for p in ["Sonnet C1", "GPT C1"]:
    viz.agent_trace(p, *im)
viz.compare([im], ["SAM 3", "five", "Sonnet C1", "GPT C1", "Sonnet C2", "GPT C2"])"""),
    M("""
## 8. Hopeless datasets (canalstenosis, xray, …)

Every pipeline is below 5 mAP on mt5: mostly medical / x-ray. With oracle scores most reach 12–32
(objects partly found, not told apart from background); canalstenosis is 0 even with oracles.
"""),
    C("""viz.classes("canalstenosis"); viz.classes("xray")
viz.compare([("canalstenosis", "test/15"), ("xray", "test/61"), ("nih-xray", "test/21")],
            ["five", "Sonnet", "five+Sonnet", "Sonnet C1"], show_labels=True)
viz.ds_table(["canalstenosis", "jellyfish", "l10ul502", "nih-xray", "train", "xray"],
             [("SAM 3", "B/B_ref_sam3_mt5_all_test"), ("five", "B/B_ref_five_mt5_all_test"),
              ("Sonnet", "B/B_sonnet_mt5_all_test"), ("five + Sonnet", "B/five+B_sonnet_w5_mt5_all_test"),
              ("10-shot (mt5)", "fs_bl_five_mt5_all_test")])"""),
    *PENDING,
]


def build(name: str, execute: bool = True) -> Path:
    nb = nbformat.v4.new_notebook()
    nb.cells = NB[name]
    nb.metadata["kernelspec"] = {
        "name": "python3",
        "display_name": "Python 3",
        "language": "python",
    }
    out = (
        RESULTS / f"{name}.ipynb"
        if name == "REPORT_FULL"
        else RESULTS / "notebooks" / f"{name}.ipynb"
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    if execute:
        NotebookClient(
            nb,
            timeout=1200,
            kernel_name="python3",
            resources={"metadata": {"path": str(out.parent)}},
        ).execute()
    nbformat.write(nb, out)
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("names", nargs="*", default=list(NB))
    p.add_argument("--no-exec", action="store_true")
    a = p.parse_args()
    for k, v in {
        "MPLCONFIGDIR": "matplotlib",
        "IPYTHONDIR": "ipython",
        "JUPYTER_RUNTIME_DIR": "jupyter-runtime",
    }.items():
        os.environ.setdefault(k, str(WD / ".cache" / v))
    os.environ["PYTHONPYCACHEPREFIX"] = str(WD / ".cache" / "pycache")  # no __pycache__ in the repo
    for n in a.names:
        f = build(n, not a.no_exec)
        print(f"{f.name}: {f.stat().st_size / 1e6:.2f} MB", flush=True)


if __name__ == "__main__":
    main()
