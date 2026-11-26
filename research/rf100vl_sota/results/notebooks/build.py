"""Generate and execute the RF100-VL result notebooks (CPU only, cached predictions).

Usage (login node, x86 tooling venv):
    .venv-x86/bin/python research/rf100vl_sota/results/notebooks/build.py [names ...] [--no-exec]

Each notebook is written to ``<name>.ipynb`` next to this file and executed in place (outputs
saved). Shared code lives in ``viz.py``. Re-run after new results arrive (workstreams A and B):
the "pending / to refresh" cells list every results JSON newer than ``viz.new_results``'s
cutoff. Figures are JPEG at 80 dpi so that each notebook stays well under 15 MB.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import nbformat
from nbclient import NotebookClient

HERE = Path(__file__).resolve().parent
WD = HERE.parents[4]  # $WORKING_DIR (caches go to $WORKING_DIR/.cache, never in the repo)


def M(text: str):
    return nbformat.v4.new_markdown_cell(text.strip("\n"))


def C(code: str):
    return nbformat.v4.new_code_cell(code.strip("\n"))


HEAD = C("""
%matplotlib inline
import viz
viz.setup()
viz.legend()
""")

PENDING = [
    M("""
## Pending / to refresh

Workstream B (MLLM levers) finished on 2026-11-21; its round-2 results are in the text above
(00_overview, 03_five_plus_mllm). Workstream A (GPU levers: box tightening, verifier on test,
distilled student, recombination) is still running; notes in `../../ws/A.md`. The cell below lists
every results JSON written after the last refresh, so a rebuild (`python build.py`) shows them; the
text above is refreshed by workstream C when A reports.
"""),
    C("viz.new_results()"),
]

FIG_IMAGES = [  # varied domains, all in mt2 (so every mini-test pipeline has them)
    ("zebrasatasturias", "test/16"),
    ("invoice-processing", "test/6"),
    ("aquarium-combined", "test/61"),
    ("aircraft-turnaround-dataset", "test/6"),
    ("dentalai", "test/121"),
    ("everdaynew", "test/1"),
    ("actions", "test/205"),
]

FULL_ROWS = """[
    ("SAM 3", "zs_sam3_all_test"), ("MM-GDINO-L", "zs_mmgdino_l_all_test"),
    ("MM-GDINO-B", "zs_mmgdino_b_all_test"), ("sam3_mx", "zs_sam3_mx_all_test"),
    ("eff3", "zs_eff3_all_test"), ("five", "zs_five_all_test"),
    ("Qwen3.5-122B alone", "zs_mllm_q122_all_test"), ("Qwen3.5-9B alone", "zs_mllm_q9_all_test"),
    ("eff3 + Qwen 9B", "zs_eff3_mllmq9_all_test"), ("five + Qwen 122B", "zs_five_mllmq122_all_test"),
    ("Mistral L4 v2 alone (round 2)", "zs_mllm_ml4v2_all_test"),
    ("GLM 5.3f v2 alone (round 2)", "zs_mllm_glmv2_all_test"),
    ("five + ML4 v2 (round 2)", "zs_five_mllmml4v2_all_test"),
    ("five + Q122 + ML4 v2 (round 2)", "zs_five_q122_ml4v2_all_test"),
    ("**five + Q122 + ML4 v2 + GLM v2 (best)**", "zs_five_q122_ml4v2_glmv2_all_test"),
    ("10-shot fs_bl_five (reference)", "fs_bl_five_all_test"),
]"""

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
]"""

NB: dict[str, list] = {}

# ============================================================================ 00 overview
NB["00_overview"] = [
    M("""
# RF100-VL zero-shot detection: overview of every pipeline

Companion of [`../README.md`](../README.md) (the text) and the method pages in
[`../methods/`](../methods/). This notebook only **shows**: the headline tables (read from the
results JSONs), the distribution over the 100 datasets, and the same test images across the
main pipelines. Every number comes from `scripts/sota/evaluate.py` (COCO mAP@[.5:.95],
maxDets 500, mean over classes then over datasets).

- **Task:** given an image and the dataset's raw class names (no labels, no dataset name), output
  boxes, labels, scores. 100 datasets, 7 domains, 14,446 test images.
- **Full test** = all test images. **mt5 / mt2** = 5 / 2 seeded test images per dataset (500 / 200),
  for expensive pipelines. Mini-test mAP is inflated (+4.7 to +7.5 on mt5) and only comparable
  within the same image set; differences under 2 mAP on mt5 (3 on mt2) are inconclusive.
"""),
    HEAD,
    M("## 1. Full test (100 datasets, 14,446 images)"),
    C(f"viz.table({FULL_ROWS})"),
    C("""viz.dist_curves([("SAM 3", "zs_sam3_all_test"), ("five", "zs_five_all_test"),
                 ("Qwen 122B alone", "zs_mllm_q122_all_test"),
                 ("five + Qwen 122B", "zs_five_mllmq122_all_test"),
                 ("five + Q122 + ML4 v2 + GLM v2", "zs_five_q122_ml4v2_glmv2_all_test"),
                 ("10-shot fs_bl_five", "fs_bl_five_all_test")],
                "full test: per-dataset mAP, sorted")"""),
    M("""
## 2. Mini-test mt5 (500 images): MLLM alone and fused with `five`

Only comparable with each other (same 500 images). Claude Opus 5.5 is not in this table: it was
stopped at 463 images and is compared on its own subset in `02_mllm_alone.ipynb`.
"""),
    C(f"viz.table({MT5_ROWS})"),
    M("""
## 3. Agents (mini-test subsets, compared on exactly the same images)

C1 = the agent detects from scratch with SAM 3 tools; C2 = the agent reviews `five`'s top-40
candidates, then its submission is merged with `five`'s other boxes. Subsets differ per row group.
"""),
    C("""viz.table([
    ("SAM 3 (187 mt2 img)", "agentC_sam3_mt2sonnet_all_test"),
    ("five (187 mt2 img)", "agentC_five_mt2sonnet_all_test"),
    ("Sonnet agent C1", "agentC_c1_sonnet_mt2_mt2sonnet_all_test"),
    ("Sonnet agent C2 merged", "agentC_c2_sonnet_mt2_m0.3_0.1_mt2sonnet_all_test"),
    ("SAM 3 (56 img)", "agent_gptsub_sam3_mt2gpt_all_test"),
    ("five (56 img)", "agent_gptsub_five_mt2gpt_all_test"),
    ("GPT-5.6 agent C1", "agent_gptsub_c1_gpt_mt2_mt2gpt_all_test"),
    ("GPT-5.6 agent C2 merged", "agent_gptsub_c2_gpt_mt2_m0.3_0.1_mt2gpt_all_test"),
    ("SAM 3 (mt5)", "B/B_ref_sam3_mt5_all_test"), ("five (mt5)", "B/B_ref_five_mt5_all_test"),
    ("Qwen3.6-35B agent C1t (mt5)", "agentC_q36_c1t_mt5_all_test"),
], domains=False)"""),
    M("""
## 4. The same test images across the main pipelines

One row per image (7 domains), one column per pipeline. Each pipeline shows its top-N boxes, N =
number of ground-truth boxes. "not run" = the image is outside that pipeline's subset.
"""),
    C(f"""viz.compare({FIG_IMAGES[:4]!r},
            ["SAM 3", "five", "Sonnet", "five+Sonnet", "Sonnet C1", "five+Qwen122B", "4-source best"])"""),
    C(f"""viz.compare({FIG_IMAGES[4:]!r},
            ["SAM 3", "five", "Sonnet", "five+Sonnet", "Sonnet C1", "five+Qwen122B", "4-source best"])"""),
    M("""
## 5. Why the task is not saturated (oracle study of `five`, full test)

From `analysis/ANALYSIS.md`: re-scoring `five`'s own boxes perfectly gives 45.0 mAP (+23.5),
snapping its matched boxes to the ground truth 35.0 (+13.5), fixing its labels 28.3 (+6.7). The
limits are, in order: ranking/scoring, box conventions, naming, recall. Failure modes with images:
`07_failure_modes.ipynb`.
"""),
    C('viz.show_png("analysis/oracles.png", 760)'),
    *PENDING,
]

# ============================================================================ 01 detectors
NB["01_detectors_fusions"] = [
    M("""
# Detectors and detector fusions: SAM 3, MM-GDINO, `sam3_mx`, `eff3`, `five`

Method page: [`../methods/detectors_fusions.md`](../methods/detectors_fusions.md).

- **SAM 3** (`facebook/sam3`): one text query per raw class name; each box takes its query's class.
- **MM-GDINO-L / -B**: the caption `"name1. name2. ..."`.
- **`sam3_mx`**: Mistral Large 4 rewrites each class name into up to 3 visual noun phrases (one
  call per dataset, sees only the list of names); SAM 3 is prompted with every phrase; self-WBF.
- **WBF** (`scripts/sota/fuse.py`): IoU 0.7, equal weights, box = score-weighted mean, score = mean
  over sources of each source's best score in the cluster (a box seen by one source is down-ranked).
  `eff3` = SAM 3 + `sam3_mx` + MM-GDINO-B; `five` = SAM 3 + MM-GDINO-L + MM-GDINO-B + `sam3_mx` +
  `mmgdino_l_mx`.
"""),
    HEAD,
    M("## 1. The name-expansion prompt (verbatim) and examples"),
    C('viz.prompt_const("scripts/sota/expand_names.py", "PROMPT")'),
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

Method page: [`../methods/mllm_alone.md`](../methods/mllm_alone.md).

For each image, one call with the image and the frozen prompt below; the model answers a JSON list
of boxes with a label from the class list and a self-reported confidence. The JSON is parsed,
coordinates mapped back to original pixels, a box without score gets 1.0, a tiny decreasing offset
by answer order breaks ties, and a label not in the class list is **dropped**. No tools, no dataset
name, no other images.
"""),
    HEAD,
    M("## 1. Prompt (verbatim, frozen before the mini-test)"),
    C("""for k in ["user", "coords", "claude_system", "codex_prefix"]:
    viz.prompt_file("scripts/sota/prompts/mllm_detect_v1.json", k)"""),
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

Method page: [`../methods/five_plus_mllm.md`](../methods/five_plus_mllm.md).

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

- **Prompt v2** (`scripts/sota/prompts/mllm_detect_v2.json`): v1 with the class names sent as a JSON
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

Method page: [`../methods/verifier.md`](../methods/verifier.md).

1. For the top 30 boxes of each image, Qwen3.5-122B sees a crop around the box with the box drawn
   in red and answers yes/no to the question below (`{desc}` = the Mistral-expanded phrases).
2. P(yes) comes from the first-token logprobs.
3. New score = s^0.75 · p^0.25; boxes beyond the top 30 get p_rest = 0.05 (α and p_rest tuned on dev).

**Status:** dev 20.35 → 24.35 (+4.0). The test run never completed (vLLM engine deaths): 72 of 100
test datasets have clean P(yes) files, so **there is no test mAP for this pipeline**. The images
below re-compute the re-scoring from those cached P(yes) (no model call). A finishes it in this round.
"""),
    HEAD,
    M("## 1. Prompt (verbatim, `scripts/sota/verify.py`)"),
    C('viz.prompt_const("scripts/sota/verify.py", "QUESTION_DESC")'),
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
  (84% of P(yes) = 0.5, LOG.md 2026-11-02); fixed by failing loudly, but the test never completed.
"""),
    C("""imgs = [x for x in [("ufba-425", "test/38"), ("water-meter", "test/31")] if viz.pred("five+verifier", *x)]
if imgs:
    viz.compare(imgs, ["five", "five+verifier"], show_labels=True, col_w=3.6)
else:
    viz.md("(ufba-425 and water-meter are among the 28 datasets without clean verifier answers.)")"""),
    *PENDING,
]

# ============================================================================ 05 agents
NB["05_agents"] = [
    M("""
# Agents: sandboxed model + SAM 3 tools (C1 from scratch, C2 reviewer of `five`)

Method page: [`../methods/agents.md`](../methods/agents.md).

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
    viz.prompt_file(f"research/rf100vl_sota/agent_c/prompts/{f}")"""),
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
  ranking, but recall 60% vs 75% for `five` (FAILURES.md). Strong agents barely use their tools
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

Method page: [`../methods/distillation.md`](../methods/distillation.md).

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
## 4. Failure modes (expected)

The student inherits the teacher's conventions and mistakes (loose boxes, code-name confusion) and
cannot learn a class the teacher never finds; a dataset with no pseudo-box keeps the zero-shot
weights.
"""),
    C("""viz.table([("student, full test", "distill5q_t0.3_all_test")], dist=False)"""),
    *PENDING,
]

# ============================================================================ 07 failure atlas
NB["07_failure_modes"] = [
    M("""
# Failure modes across pipelines (atlas)

Text: `analysis/failures/FAILURES.md` (mt5 numbers) and `analysis/ANALYSIS.md` (full-test oracles).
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
    out = HERE / f"{name}.ipynb"
    if execute:
        NotebookClient(
            nb, timeout=1200, kernel_name="python3", resources={"metadata": {"path": str(HERE)}}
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
    sys.path.insert(0, str(HERE))
    for n in a.names:
        f = build(n, not a.no_exec)
        print(f"{f.name}: {f.stat().st_size / 1e6:.2f} MB", flush=True)


if __name__ == "__main__":
    main()
