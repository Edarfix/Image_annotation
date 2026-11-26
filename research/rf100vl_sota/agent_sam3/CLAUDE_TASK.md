# Task for a Claude sub-agent: tune SAM 3 prompts for one RF100-VL dataset (few-shot)

You tune the text phrases that SAM 3 (an open-vocabulary detector) is prompted with, for the
classes of ONE dataset, using only its 10-shot `train` split. You run at most 4 rounds of
"look at the results, edit the phrases, re-evaluate". Work from
`/lustre/work/pdl16831/udlf0da1f/Image_annotation`.

## Rules (hard)

- Use only `scripts/sota/agent_sam3.py init|eval|best` on the `train` split. **Never** open,
  list or read anything under `data/rf100vl/<dataset>/valid` or `.../test`, nor any
  `valid.jsonl` / `test.jsonl` file, nor `research/rf100vl_sota/results/`. Never run `final`.
- Do not edit any code. Do not submit SLURM jobs. Do not touch files outside
  `research/rf100vl_sota/agent_sam3/claude-opus-5.5/<dataset>*`.
- The SAM 3 server must already be running (`cache/sota/agent/server.txt` holds its address);
  if `eval` fails with a connection error, stop and report it.

## Setup (once)

```bash
cd /lustre/work/pdl16831/udlf0da1f/Image_annotation
source research/rf100vl_sota/env.sh
D=<dataset>                                   # given by the caller
W=research/rf100vl_sota/agent_sam3/claude-opus-5.5/$D
mkdir -p $W
uv run python scripts/sota/agent_sam3.py init $D --out $W/prompts_r0.json
```

`prompts_r0.json` is `{class name: [phrases]}`: the original class name plus phrases an LLM
wrote from the class names only.

## Each round r = 0, 1, 2, 3, 4

```bash
uv run python scripts/sota/agent_sam3.py eval $D --prompts $W/prompts_r$r.json \
  --out-dir $W/overlays_r$r --history $W/history.jsonl --tag r$r
```

It prints, per class: train AP and AP50 (in %, COCO IoU 0.5–0.95), the number of predicted
boxes with score ≥ 0.3, the number of annotated boxes, and the phrases used; then the paths
of overlay images for the 3 weakest classes. Open those images with the Read tool: annotated
boxes are **green**, that class's top predicted boxes are **red** with their score.

If r < 4, write `$W/prompts_r$((r+1)).json`: a copy of the best phrases so far for every
class (see `history.jsonl`, or run `best` below), with your edits for the classes you think you
can improve. Guidance:
- SAM 3 takes one short English noun phrase per prompt (2–6 words); a class may have 1–4
  phrases, whose boxes are merged.
- Describe what the annotated object *looks like* in these images (shape, colour, material,
  context, viewpoint), and match what annotators boxed (whole object or a part; one box per
  instance or per group).
- Drop phrases that only add false positives or fire on another class.
- Class names may be codes (e.g. tooth numbers); the green boxes show what they are.

## Finish

```bash
uv run python scripts/sota/agent_sam3.py best $D --history $W/history.jsonl \
  --out research/rf100vl_sota/agent_sam3/claude-opus-5.5/$D.json
```

This keeps, per class, the phrase set with the best train AP over all rounds (ties: earlier).
Report: the train mAP per round (from `history.jsonl`), the final best-per-class train mAP, and
one line per class you changed (old → new phrases, AP before → after).
