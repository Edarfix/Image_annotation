"""Report section: an agent that builds a pipeline from the 10 shots (p40_builder, workstream A2).

``cells()`` returns the notebook cells; numbers are read at run time from results JSONs and the
harness records (``ovannot.rf100vl.viz_builder``), never written here.
"""

from __future__ import annotations

try:
    from scripts.report_sections.cells import C, M
except ImportError:  # imported with scripts/ on sys.path
    from report_sections.cells import C, M

TAG = "pilot_v1"
DEV = ["into-the-vale", "2024-frc", "paper-parts"]  # the 3 dev datasets whose session ran


def cells() -> list:
    out = [
        M("""
### 5.3 An agent that builds a pipeline from the 10 shots (`p40_builder`), dev pilot

**Question.** Given one dataset's official 10-shot split (about 10 boxes per class), class names, a
GPU and the web, can a coding agent build a better annotation pipeline for that dataset than our
fixed 10-shot pipelines (`p20_finetune`, `fs_top`)? The builder is Claude Code (Opus 5.5). It may
search for papers, code and models, download models, install packages, write and run code,
fine-tune, and cross-validate on its 10 shots. It leaves `pipeline/predict.sh`; the **harness**, not
the agent, runs it on the held-out images (never shown to the agent) and the frozen evaluation
scores it. Setting: few_shot. Design and residual risks: `logs/question.txt` Q-A2-1; code:
`src/ovannot/rf100vl/builder/`; pipeline: [`configs/pipelines/p40_builder`](../configs/pipelines/p40_builder/).

```mermaid
flowchart LR
  D[10-shot train split] --> A[anonymised copy] --> S[sandbox]
  S --> B[Claude Code session]
  B -- run --> G[1-GPU container, no network]
  B -- hf_download / pip / download --> F[harness-side filtered downloads]
  B -. every call .-> H[hook + logs] --> U[automatic audit]
  B --> P[pipeline/predict.sh]
  P --> R[harness runs it on held-out images] --> E[frozen evaluation]
```
"""),
        M("""
#### Sandbox and anti-cheating

RF100-VL's labelled datasets are public (Roboflow Universe, Hugging Face mirrors, the benchmark's
site and GitHub), so the builder must not reach any label beyond its 10 shots. Isolation is
structural; the check afterwards is a cheap automatic script (owner's rule, 2026-12-02).

- **What the agent gets**: a sandbox outside the repository under a random id, with the 10-shot
  `train` images renamed `img_00000.jpg`..., a COCO file reduced to ids, sizes, boxes and categories
  (names verbatim, part of the setting), a task statement, the benchmark's scoring script and a
  box-drawing script. No dataset name, Roboflow file name or id, domain, nor held-out image.
- **Claude Code**: tools Read / Write / Edit / Glob / Grep (sandbox only: a PreToolUse hook resolves
  every path and denies anything outside), WebSearch / WebFetch (the hook denies roboflow.com,
  rf100-vl.org, kaggle.com, Hugging Face dataset pages and API, URLs or queries naming RF100 or the
  hidden dataset), and our MCP server. No Bash, no subagent, no skill, no user settings, CLAUDE.md or
  memory; telemetry off.
- **Commands** (`run`): `bash -c` in the vLLM container on the session's GPU, with no network and
  only the sandbox and a model-only Hugging Face cache mounted (not the repository, `data/`, the
  main cache, which holds the RF100-VL mirror, nor `$HOME`).
- **Downloads** go through harness tools that check and log: `hf_download` (model repos only;
  refused when the id, tags, card datasets or README name roboflow, RF100 or the dataset),
  `pip_install` (PyPI names only, denylist), `download` (URL and every redirect checked).
- **Audit** after each session (no model, no GPU): tools offered and called; paths outside the
  sandbox in the agent's inputs; attempts on blocked sources and whether they were allowed;
  "roboflow" / "rf100" / the dataset name in inputs and results; md5 of every sandbox file against
  the held-out images. A violation scores the dataset 0.
- **Residual risks**: class names can identify a dataset and a copy may exist on a host not in the
  denylist; public checkpoints fine-tuned on the same Roboflow dataset are caught only if their card
  says so; foundation models may have seen Roboflow data in pre-training (as for every pipeline);
  the file-tool guard is enforced by Claude Code (hook), the command guard by the OS (container).
"""),
        C(f'from ovannot.rf100vl import viz_builder as vb\nvb.audit("{TAG}")'),
        M("""
#### Budgets (per dataset, enforced by the harness)

One 1-GPU holder job per session whose SLURM `--time` is the hard GPU cap (2.5 h of session + 1 h
for the harness's prediction run; the job also ends itself if the driver stops). Claude: 1.5M tokens
(input + cache creation + cache read + output, summed live from the stream; the process is killed at
the cap) and 80 turns. Every tool result ends with the budget left. At most 2 sessions run at a time
(they share the owner's subscription with the other agents).
"""),
        M("""
#### Pilot results on 3 dev datasets (`valid`, sparse labels: `logs/question.txt` Q5); a pilot, not a benchmark result

**Pilot only**: 3 of the 5 dev datasets; the sessions of ufba-425 and
apoce-aerial-... never ran (the subscription's usage limit was reached: HTTP 429, 0 tokens) and are
marked FAILED, not scored. No test dataset was run. `builder` = the agent's pipeline; references on the same images: `fs_top` (10-shot top fusion) and
`p20 ft-L` (MM-GDINO-L fine-tuned per dataset). `odd` = the odd-id half of `valid`, which no pipeline
used (p20 and fs_top selected their checkpoint on the even half; the builder saw no `valid` image).
GPU-h is the holder job's elapsed time (session + prediction); tokens from the session's stream.
"""),
        C(f'vb.results("{TAG}")\nvb.projection("{TAG}")'),
        C(f'vb.tools("{TAG}")'),
        M("""
#### What the agent built, and failure modes (from the sessions' logs)

- No session used WebSearch or WebFetch, nor `hf_download`: the agents built from the models
  already in the sandbox's cache (SAM 3, SigLIP 2, MM-GDINO-L, Qwen3-VL-30B) plus, on paper-parts,
  `ultralytics` from PyPI and COCO YOLO11 weights from the Ultralytics GitHub release (licence
  AGPL-3.0, recorded by the audit log, not yet in `configs/models/`).
- into-the-vale: SAM 3 with a dozen text prompts, then a SigLIP 2 crop classifier trained on the
  labelled boxes; 18 min of session. 2024-frc: MM-GDINO-L fine-tuned with a loss that does not push
  unlabelled objects of unlabelled classes to background. paper-parts: two fine-tuned YOLO11
  detectors fused with zero-shot Qwen3-VL-30B boxes; its own cross-validation was low and its
  held-out score (table above) is far below the fine-tuned MM-GDINO-L of p20: the weakness was visible to the
  agent in its own cross-validation, yet it shipped this pipeline.
- The three sessions ended by themselves (no cap hit), just under the 1.5M-token cap (table above).
"""),
    ]
    for ds in DEV:
        out.append(C(f'vb.built("{TAG}", "{ds}")\nvb.sandbox_files("{TAG}", "{ds}", k=8)'))
    return out
