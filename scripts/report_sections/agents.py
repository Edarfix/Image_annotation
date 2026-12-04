"""REPORT_FULL section 5, agents (workstream A3, 2026-12-02..03): what an agent is here, the
tools, v1 (C1 / C2), v3 and v4 (minimal prompt, 0-shot and 1-shot, five models), cost, a full
trace, failure modes. Every number shown by a code cell is read from a results JSON or a run's
files; numbers in the text were copied from them (rule 7)."""

from __future__ import annotations

try:
    from .cells import C, M
except ImportError:  # run as a script (preview)
    from cells import C, M

from pathlib import Path

METRICS = Path(__file__).resolve().parents[2] / "results" / "metrics"
MODELS = [("opus", "Claude Opus 5.5"), ("astra", "GPT-6.2-astra"), ("ml4", "Mistral Large 4"),
          ("glm", "GLM 5.3 flash"), ("q122", "Qwen3.5-122B")]  # fmt: skip


def have(name: str) -> bool:
    """A run is shown only once its results JSON is stored (pending runs are listed in the text)."""
    return (METRICS / f"{name}.json").exists()


def rows(pairs: list) -> list:
    return [(label, name) for label, name in pairs if have(name)]


ARMS = {"0-shot": "s0", "1-shot (a) drawn + listed": "s1", "1-shot (b) + crops": "s1c"}
DEV_GRID = repr([
    (name, {col: f"p30_v4a_{k}_{a}_agent_dev10_dev_valid" for col, a in ARMS.items()
            if have(f"p30_v4a_{k}_{a}_agent_dev10_dev_valid")})
    for k, name in MODELS if have(f"p30_v4a_{k}_s0_agent_dev10_dev_valid")
] + [("Qwen3.5-122B v3 (for comparison)", {"0-shot": "p30_v3_q122_s0_agent_dev10_dev_valid",
                                           "1-shot (a) drawn + listed": "p30_v3_q122_s1_agent_dev10_dev_valid"})])  # fmt: skip
DEV_COLS = repr([(col, "") for col in ARMS])
DEV_REFS = repr(rows([
    ("SAM 3 alone, verbatim names (`zero_shot`)", "p30_ref_sam3_agent_dev10_dev_valid"),
    ("MM-GDINO-L alone, verbatim names (`zero_shot`)", "p30_ref_mmgdino_l_agent_dev10_dev_valid"),
    ("`five` (LLM-rewritten names)", "p30_ref_five_agent_dev10_dev_valid"),
    ("`all9` (LLM-rewritten names)", "p30_ref_all9_agent_dev10_dev_valid"),
    ("`top_tight` (LLM-rewritten names)", "p30_ref_top_tight_agent_dev10_dev_valid"),
    ("`fs_top` (`few_shot`, all 10 shots)", "p30_ref_fs_top_agent_dev10_dev_valid"),
]))  # fmt: skip
ZS_PAIRS = rows(
    [(f"{n} agent v4, 0-shot", f"p30_v4a_{k}_s0_agent_test10_all_test") for k, n in MODELS]
    + [("Qwen3.5-122B agent v3, 0-shot", "p30_v3_q122_s0_agent_test10_all_test"),
       ("SAM 3 alone, verbatim names", "p30_ref_sam3_agent_test10_all_test"),
       ("MM-GDINO-L alone, verbatim names", "p30_ref_mmgdino_l_agent_test10_all_test")]
)  # fmt: skip
LLM_PAIRS = rows([
    ("`five` (LLM-rewritten names)", "p30_ref_five_agent_test10_all_test"),
    ("`all9` (LLM-rewritten names)", "p30_ref_all9_agent_test10_all_test"),
    ("`top_tight` (LLM-rewritten names)", "p30_ref_top_tight_agent_test10_all_test"),
])  # fmt: skip
FS_PAIRS = rows(
    [(f"{n} agent v4, 1-shot (b)", f"p30_v4a_{k}_s1c_agent_test10_all_test") for k, n in MODELS]
    + [("Qwen3.5-122B agent v3, 1-shot (a)", "p30_v3_q122_s1_agent_test10_all_test")]
)  # fmt: skip
ZS_TEST, LLM_TEST, FS_TEST = repr(ZS_PAIRS), repr(LLM_PAIRS), repr(FS_PAIRS)
SHORT = {"Claude Opus 5.5": "Opus", "GPT-6.2-astra": "GPT-6.2", "Mistral Large 4": "ML4",
         "GLM 5.3 flash": "GLM", "Qwen3.5-122B": "Qwen"}  # fmt: skip
DS_ROWS = repr(
    [(SHORT[label.split(" agent")[0]] + (" v3" if " v3" in label else " v4") + " 0s", name)
     for label, name in ZS_PAIRS if " agent " in label]
    + [(SHORT[label.split(" agent")[0]] + " v4 1s", name) for label, name in FS_PAIRS if " v4" in label]
    + [("SAM 3", "p30_ref_sam3_agent_test10_all_test"), ("top_tight", "p30_ref_top_tight_agent_test10_all_test")]
)  # fmt: skip
RUNS_TEST = repr(
    [(f"{n}, 0-shot", f"v4a_{k}_s0_test") for k, n in MODELS if have(f"p30_v4a_{k}_s0_agent_test10_all_test")]
    + [(f"{n}, 1-shot", f"v4a_{k}_s1c_test") for k, n in MODELS if have(f"p30_v4a_{k}_s1c_agent_test10_all_test")]
)  # fmt: skip
TEST10 = (
    '["bees", "bibdetection", "defect-detection", "halo-infinite-angel-videogame", "inbreast", '
    '"lacrosse-object-detection", "screwdetectclassification", "signatures", "sssod", "train"]'
)


def cells() -> list:
    return [
        M("""
## 5. Agents: a model that calls tools — [`p30_agent`](../configs/pipelines/p30_agent/)

**What an agent is here.** A multimodal model works on ONE image in a loop. It receives the image
and the class names (and, in the 1-shot setting, one labelled training image), then calls tools as
it decides, reads their answers (text and images), and ends by calling `submit` with its boxes,
each with a class and a score. The harness (`ovannot.rf100vl.agent`) makes a session directory
outside the repository holding only a copy of the image, the class names and the address of a
SAM 3 server; no dataset name, no label of the image, no other file. The tools run in a local MCP
server (Claude Code, Codex) or in the project's own loop over an OpenAI-style chat API (vLLM,
Mistral API); the transcript is audited (any tool other than the four voids the image). The
submission is scored as it is, with the official evaluation (no merge with another pipeline,
except C2 of §5.1).

**The four tools** (`ovannot.rf100vl.agent.tools`): `detect` (SAM 3 prompted with short text
phrases, on the image or a region; numbered boxes with scores), `zoom` (a region at higher
resolution), `show_boxes` (detector ids or the agent's own boxes drawn on the image or a region)
and `submit` (detector ids, whole queries above a minimum score, and the agent's own boxes, each
with a class and a score). Budget: 12 tool calls before `submit`; turn limit per run.
"""),
        C("""from ovannot.rf100vl import viz, viz_agents as va
viz.agent_tools()"""),
        M("""
### 5.1 Version 1 (2026-11-19..21): C1 from scratch, C2 reviewer of `five`

C1 = image + class names only; C2 = also `five`'s 40 best boxes (listed and drawn), the agent keeps,
relabels, re-scores or adds boxes, and its submission is merged with `five`'s other boxes (shown
candidates left out × 0.3, never shown × 0.1; frozen on a dev pilot). Models: Claude Sonnet 5.5
(Claude Code CLI), GPT-5.6 (Codex CLI, effort medium), Qwen3.6-35B (open loop). Prompts
`system_v2.md` (C1) and `system_c2_v1.md` (C2), with a suggested procedure. `five` uses
LLM-rewritten class names, so C2 belongs to that setting, not to verbatim zero-shot. The Sonnet
rows are scored on the **183** mt2 images both Sonnet runs covered (C1 ran on 187, C2 on 183).
"""),
        C("""viz.table([
    ("GPT-5.6 C1 (mt2, 200 images)", "M_mt2_c1_gpt_mt2_mt2_all_test"),
    ("GPT-5.6 C2 merged (mt2)", "M_mt2_c2_gpt_mt2_m0.3_0.1_mt2_all_test"),
    ("`five` (mt2)", "M_mt2_five_mt2_all_test"),
    ("Sonnet C1 (183 mt2 images)", "agentC_c1_sonnet_mt2_mt2sonnet_all_test"),
    ("Sonnet C2 merged (183)", "agentC_c2_sonnet_mt2_m0.3_0.1_mt2sonnet_all_test"),
    ("GPT-5.6 C2 merged (183)", "M_mt2sonnet_c2_gpt_mt2_m0.3_0.1_mt2sonnet_all_test"),
    ("`five` (183)", "M_mt2sonnet_five_mt2sonnet_all_test"),
    ("Qwen3.6-35B C1t (mt5)", "agentC_q36_c1t_mt5_all_test"),
], domains=False)"""),
        M("""
C2 (39.63) beats `five` (31.30) by 8 mAP on mt2, but the reviewer gets `five`'s candidates; C1,
from scratch, gets 33.68. Sonnet made about one `detect` per image and never zoomed; GPT zoomed
often for no clear gain. Cost: about $0.02 API-equivalent per image for Sonnet, about 100k input
tokens per image for GPT.

### 5.2 Version 3 (2026-11-30): short prompt, no candidates, Qwen3.5-122B only

The owner's short prompt plus the scoring rules (`system_v3.md`), 0-shot and 1-shot (the 10-shot
train image showing the most classes, boxes drawn and listed), 10 dev images (agent dev10: 2
`valid` images of each dev dataset) and 10 test images (agent test10: one mt2 image of 10 non-dev
datasets). Only Qwen3.5-122B was run.
"""),
        C("""viz.table([
    ("Qwen3.5-122B v3 0-shot, dev10", "p30_v3_q122_s0_agent_dev10_dev_valid"),
    ("Qwen3.5-122B v3 1-shot, dev10", "p30_v3_q122_s1_agent_dev10_dev_valid"),
    ("Qwen3.5-122B v3 0-shot, test10", "p30_v3_q122_s0_agent_test10_all_test"),
    ("Qwen3.5-122B v3 1-shot, test10", "p30_v3_q122_s1_agent_test10_all_test"),
    ("SAM 3 alone, test10", "p30_ref_sam3_agent_test10_all_test"),
    ("`top_tight`, test10", "p30_ref_top_tight_agent_test10_all_test"),
], domains=False, dist=False)"""),
        M("""
v3 Qwen stayed at the level of SAM 3 alone on test10 (31.77 vs 32.88) and far below `top_tight`
(52.64); the errors were wrong sibling classes (`friendly` for `enemy`, `Torx` for `Philips`) and
tooth numbers. A harness problem explains part of it (found while preparing v4): Qwen answers
coordinates in its native 0-1000 frame, which the v3 harness read as pixels (11 of 151 regions
beyond the image, e.g. [680, 420, 850, 550] on a 720×719 image).

### 5.3 Version 4 (2026-12-02..03): minimal prompt, five models, 0-shot and 1-shot

**What changed** (`logs/question.txt` Q8, `logs/improvement.txt` 2026-12-02 [A3]):
- **Prompt v4**: only the task, how it is evaluated (per-class AP over IoU 0.50-0.95, ranking by
  score, 500 boxes, duplicates and wrong classes are false positives, tight boxes, a low-scored
  extra box costs little), the tools and the budget. No strategy; never the dataset name.
- **Harness**: each model works in the coordinate frame its one-call detector run used
  (Qwen3.5-122B and Mistral Large 4: relative 0-1000; Claude, GPT, GLM: pixels); Claude Opus 5.5
  sees images up to 2576 px / 3.75 MP (its vision limit), the others up to 1568 px; zoom and
  `show_boxes` images carry a coordinate ruler in a white margin; a region beyond the image is
  clipped and the answer says so; malformed tool arguments return an error instead of ending the
  run. The SAM 3 tool server ran on a CPU node (GPU queue; same checkpoint, bf16; box scores
  differ slightly from the GPU server of v1-v3).
- **1-shot display**: the same example as v3 (one image of the official 10-shot `train` split,
  the one with the most classes; 1 to 5 boxes) shown (a) drawn and listed, as v3, or (b) the same
  plus one image with each labelled box cropped and enlarged. (b) was frozen from dev.
- **Protocol**: one dev version (v4a), frozen, then test10. Paid models on dev and mini-tests only.
"""),
        C("""for f in ["system_v4.md", "user_v4.txt", "user_v4_1shot_crops.txt"]:
    viz.prompt_file(f"configs/rf100vl/agent/prompts/{f}")"""),
        M("""
**The first message of a 1-shot run**, rebuilt with the harness's own code (`screwdetectclassification`
`test/18`, Claude Opus 5.5): the example with its labels drawn, the enlarged crops, the image to
annotate, then the text.
"""),
        C(
            'va.first_message("v4a_opus_s1c_test", "screwdetectclassification", "test/18", width=380)'
        ),
        M("""
**Dev (agent dev10, 10 images, 5 datasets).** One version only. Dev labels are sparse (§10: about
1.5 boxes per image), so every unlabelled object an agent finds counts as a false positive; with
10 images one image moves the mean by up to 10 mAP. GPT-6.2-astra ran display (b) only (about
117k input tokens per image). Qwen3.5-122B v4a is **pending**: its vLLM job failed at start-up
(another process held 36 GiB of one GPU) and the cluster was then reserved (2026-12-04..09).
"""),
        C(f"""va.grid("agent v4a, agent dev10 mAP", {DEV_GRID}, {DEV_COLS})
viz.table({DEV_REFS}, domains=False, dist=False)"""),
        M("""
**Test (agent test10: 10 images, 10 datasets, one image each).** Frozen v4a. Zero-shot (verbatim
class names) first, with the references on the same images; the LLM-rewritten-names fusions are a
separate setting, shown for scale only. Then 1-shot (`few_shot`), not ranked with zero-shot.
**Pending** (not run): GPT-6.2-astra 1-shot and Qwen3.5-122B v4a (no compute node until
2026-12-09), the mt2 runs of Claude Opus 5.5 (owner, 2026-12-04: no further Anthropic-model runs
until the remaining subscription tokens are allotted). With one image per dataset, a dataset
moves the mean by up to 10 mAP and differences under about 10 mAP are noise.
"""),
        C(f"""viz.table({ZS_TEST}, domains=False, dist=False)
viz.table({LLM_TEST}, domains=False, dist=False)
viz.table({FS_TEST}, domains=False, dist=False)"""),
        C(f"viz.ds_table({TEST10}, {DS_ROWS})"),
        M("""
**Cost and behaviour per image** (test10, from the records): tokens include the cached input
re-read at each turn.
"""),
        C(f"va.run_stats({RUNS_TEST})"),
        M("""
**Where the boxes go** (test10, IoU 0.5):
"""),
        C(f"va.failure_modes({RUNS_TEST})"),
        M("""
#### One run in full: Claude Opus 5.5, 0-shot, `halo-infinite-angel-videogame` `test/51`

Ground truth: one `enemy` and its `enemy-head` (v3 Qwen labelled both `friendly`). Every model
message, tool call and tool answer (images as returned) from the Claude Code transcript; the model's
thinking is not logged by the CLI.
"""),
        C(
            'va.first_message("v4a_opus_s0_test", "halo-infinite-angel-videogame", "test/51", width=320)'
        ),
        C(
            'va.claude_trace("v4a_opus_s0_test", "halo-infinite-angel-videogame", "test/51", width=360)'
        ),
        C("""viz.PIPES.update({"Opus v4 0-shot": "agent_c/v4a_opus_s0_test", "GPT-6.2 v4 0-shot": "agent_c/v4a_astra_s0_test",
                   "ML4 v4 0-shot": "agent_c/v4a_ml4_s0_test", "Qwen v3 0-shot": "agent_c/v3_q122_s0_test"})
viz.compare([("halo-infinite-angel-videogame", "test/51"), ("screwdetectclassification", "test/18"), ("train", "test/21")],
            ["SAM 3", "Qwen v3 0-shot", "Opus v4 0-shot", "GPT-6.2 v4 0-shot", "ML4 v4 0-shot"], show_labels=True,
            label_len=14, col_w=3.2)"""),
        M("""
**Reading.**
- **The two strongest models are the first agents above the detectors with verbatim names.** On
  test10, 0-shot, GPT-6.2-astra gets 51.73 and Claude Opus 5.5 49.63, against 32.88 for SAM 3 and
  33.69 for MM-GDINO-L on the same images, and about the level of `top_tight` (52.64, LLM-rewritten
  names, another setting). Mistral Large 4 (32.39) and GLM 5.3 flash (32.42) stay at the detectors'
  level, as Qwen3.5-122B did in v3 (31.77). Ten images, one per dataset: the gap of about 17 mAP is
  above the noise, the order of astra and Opus is not.
- **1-shot (b)** adds 7.8 for Opus (57.42) and 10.9 for Mistral Large 4 (43.31), nothing for GLM
  (31.85). On dev the 1-shot arms were within noise of 0-shot for Opus and GLM; Mistral Large 4
  fell to 21.97 with the example drawn and listed (a) and recovered to 41.67 with the crops (b),
  which is why (b) was frozen (`logs/question.txt` Q8).
- **Errors.** Most wrong boxes are unlabelled objects or loose boxes; the wrong-class boxes are
  sibling classes (screw heads, `fastener` vs `missing fastener`, `decayed tooth` vs `black stain`)
  and Opus's deliberate hedges: when unsure it submits the same box under a second class at a
  low score (the trace above: `enemy` 0.9 and `friendly` 0.2), which costs little under the
  per-class ranking; part of Opus's 11 wrong-class boxes (0-shot) are such hedges. `train` (tooth
  decay) stays near 0 for every agent and reference (best: GLM 1-shot, 10.1).
- **Cost per image** (test10, 0-shot): Opus about 17k input tokens (84% cached), 1.3 tool calls,
  54 s, $0.041 API-equivalent; GPT-6.2-astra about 91k input tokens, 3.4 tool calls (it zooms),
  6 min; Mistral Large 4 $0.013 and GLM 5.3 flash $0.003 (API list price). Opus mostly makes one
  `detect` with a few phrases and submits; the extra tool calls of astra buy little.
- **Dev vs test.** On dev (sparse labels) all v4 agents beat SAM 3 alone (40.72), Opus and astra
  by about 20 mAP; the 10-shot fusion `fs_top` (66.57, `few_shot`, all 10 shots) stays above every
  1-shot agent.
"""),
    ]


if __name__ == "__main__":
    print(len(cells()), "cells")
