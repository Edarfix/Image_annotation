# Agent + SAM 3 prompt-refinement loop (test C, 2026-11-02)

Setting: **few-shot** (class names + the 10-shot `train` split with its labels). An agent edits
the phrases SAM 3 is prompted with, per class; phrases are scored by train-shot AP; per class
the best phrase set over the rounds is kept; the chosen prompts are then run on dev `valid`.
Selection never reads `valid` labels.

Code:
- `scripts/sota/sam3_prompt_server.py` + `.sbatch`: SAM 3 on one GPU, FastAPI on
  `0.0.0.0:20000+jobid%20000`, address in `cache/sota/agent/server.txt`; caches vision features
  per image and results per (image, phrase). Same model and scoring as `propose.py sam3`.
- `scripts/sota/agent_sam3.py`: `init | eval | best | loop | final` (see its docstring).
  Class-wise merge of phrases = `fuse.py` WBF on one source at IoU 0.7, as `sam3_mx_self`.
- `CLAUDE_TASK.md`: the same loop run by hand by a Claude sub-agent.

Like-for-like dev `valid` baselines (`results/agentbase_*`):
- SAM 3, plain names: 16.22 (`results/zs_sam3_dev_valid.json`);
- SAM 3, names + Mistral-expanded phrases, self-WBF 0.7 (`sam3_mx_self`) = round 0 of the
  loop: 17.87 (raw union without self-WBF: 14.42).

## Results

(filled in below as runs finish)
