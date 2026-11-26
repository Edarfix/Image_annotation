# <pipeline id>: <one-line description>

Status: <prototype | dev done | mini-test done | full test done>. Owner workstream: <WS>. Date: <YYYY-MM-DD>.

## 1. Setting
zero-shot (class names only) / other (say which, D4). What the pipeline may see.

## 2. How it works
Stages in order, with the script and the command that reproduces it. A small diagram if useful.

## 3. Models
Exact ids / revisions / API model names, where they run (GPU type and count, API, subscription),
licence (for open models), resolution sent to each model.

## 4. Prompt(s)
Path of each prompt file, then the prompt **verbatim** (system and user parts), with the
template variables named.

## 5. What the model has in context for one image
An exhaustive list: image (resolution, any resize or tiling), class names (raw or expanded, by
whom), system prompt, tool descriptions, previous tool results, anything else. State explicitly
what it does NOT have (dataset name, labels, other images, internet).

## 6. Tools and sandbox
Tools (name, input, output, what model is behind each) and how the sandbox is enforced and
checked (e.g. `--tools ""`, MCP-only, event log audit). "None" for single-call pipelines.

## 7. Calibration
What was tuned (prompt variants, thresholds, coordinate format, weights), on which data (dev
only), the values tried, and the chosen value with its dev score.

## 8. Evaluation data
dev / mt2 / mt5 / mt10 / full test: which were run, number of images, failures (no answer,
parse errors, truncation).

## 9. Performance
Table: mAP, AP50, per-domain mAP, on each evaluation set run, with the results JSON path.
Comparison with the reference pipelines on the **same** images (SAM 3, `five`).

## 10. Distribution over the 100 datasets
Quantiles (min / p10 / median / p90 / max) of per-dataset mAP, number of datasets at ~0,
best and worst 5 datasets, and a link to a plot or table produced by a script.

## 11. Cost
GPU-hours, tokens (in / out), $ (paid API or API-equivalent), wall time, latency per image.

## 12. Failure modes and reading
What goes wrong (with 2-3 concrete examples), what limits it, what to try next.
