# Agents: a sandboxed model with SAM 3 tools

Variants:

- **C1:** the agent detects from scratch.
- **C2:** the agent reviews `five`'s candidates.

Agents run: Claude Sonnet 5.5, GPT-5.6, Qwen3.6-35B-A3B.

Notebook with images and transcripts: [`../notebooks/05_agents.ipynb`](../notebooks/05_agents.ipynb).
Source: `report/REPORT_FULL.md` §3.8, `analysis/failures/FAILURES.md`.

## 1. How it works

Scripts: `scripts/sota/agent_run.py`, `agent_mcp.py`, `agent_tools.py`, `agent_openloop.py`.

For each image, the harness:

1. makes a session directory outside the repository. It holds only a copy of the image, the class
   names and the address of a SAM 3 HTTP server;
2. runs the agent from an empty temporary directory, with a stdio MCP server as its **only** tools;
3. after the run, audits the transcript, reads `submission.json` and maps the boxes back to
   original pixels.

**C2 merge** (`agent_merge.py`). The final prediction is the agent's submission, plus `five`'s
other boxes:

- shown candidates the agent left out: score × 0.3;
- never-shown boxes (beyond the top 40): score × 0.1;
- a void run falls back to `five`.

## 2. Tools

The tools were chosen by us, not by the agent. Coordinates are in pixels of the image shown (long
side ≤ 1568).

| Tool | Input | Output | Behind it |
|---|---|---|---|
| `detect` | 1–8 short noun phrases, optional crop region | boxes with ids `<query>.<k>` and scores (≥ 0.05 listed, top 25 per query; lower ones kept for submission by query) | SAM 3 on the full image, or on a crop at higher resolution |
| `zoom` | region | the crop, upscaled (≤ 1024 px) | Pillow |
| `show_boxes` | detector ids and/or own boxes, optional region | image with numbered boxes drawn | Pillow |
| `submit` | whole queries (with min_score), single ids (with optional own score), own boxes (label + score) | final answer | – |

## 3. Sandbox and audit

**Claude:**

```text
claude -p --tools "" --mcp-config CFG --strict-mcp-config --allowedTools mcp__det__* --setting-sources "" --no-session-persistence --max-turns N
```

The audit requires that only `mcp__det__*` tools are offered and called.

**GPT:**

- `codex exec --json` with an isolated `CODEX_HOME` (auth only);
- shell and web tools disabled by flags;
- any non-MCP item in the event log voids the image.

**Qwen:** the loop is our own script, and the model can only emit calls to the 4 tools.

**Result:**

- 0 sandbox violations.
- 5 GPT images were voided: they exited with code 1 when the usage limit hit mid-run.
- The agent never sees the dataset name, split, paths, labels or the internet. The SAM 3 server
  sees only the image.

## 4. Prompts (verbatim, `research/rf100vl_sota/agent_c/prompts/`)

C1 system prompt (`system_v2.md`, frozen):

```text
You are an object detection agent. You receive one image and a list of class names. Find every object in the image that belongs to one of the classes and submit a bounding box, a class label and a confidence score for each.

How you are scored: COCO mAP (box IoU 0.50 to 0.95, averaged over classes). Therefore:
- every instance counts, including small, partly hidden or cut-off ones; one box per object;
- boxes must be tight; the detector's boxes are usually tighter than boxes you estimate yourself, so prefer them;
- scores only rank detections: an extra low-score box costs little, a missed object costs a lot, a confident wrong box costs more. Keep doubtful but plausible detections at a lower score instead of dropping them;
- a box with the wrong class label is both a miss and a false positive.

Tools (all coordinates are pixels [x0, y0, x1, y1] of the image you were shown):
- detect: SAM 3, an open-vocabulary detector prompted with short noun phrases. Your main source of boxes.
- zoom: look closer at a region.
- show_boxes: see detector boxes (by id) or your own boxes drawn on the image.
- submit: your final answer. Call it exactly once, at the end.

The class names come from an annotation project: they may be jargon, abbreviations, codes, misspelled, in another language, or overlap (e.g. 'note' and 'notes'). Work out from the image and the names what each class most likely means, and prompt the detector with words for what the object looks like (try several phrasings of a class in one call when unsure). When two classes are near-synonyms, decide from the image which objects belong to which.

Procedure:
1. Look at the image. Always call detect first, with every class name and/or visual paraphrases (up to 8 prompts per call; several calls in one turn when there are more classes). Your own box estimates are much less precise than the detector's.
2. Check what is doubtful: show_boxes on ids you are unsure of, zoom on small or crowded areas, detect with a region for tiny objects, rephrase prompts that found nothing.
3. Submit: keep clean queries whole down to a low min_score (e.g. 0.05) so that low-confidence true objects still count, pick single ids (with your own score) when a query mixes right and wrong boxes, put each box under the right class, and add your own boxes only for clear objects the detector missed.

Budget: at most 12 tool calls besides submit, and few turns: make independent calls in the same turn. Be brief in your reasoning and do not narrate. Never finish without calling submit.
```

C1 user message (`user_v1.txt`), with the image attached:

```text
Image size: {width}x{height} pixels.
Classes ({n_classes}): {classes_json}
Detect every instance of these classes in the image, then call submit.
```

C2 system prompt (`system_c2_v1.md`, frozen):

```text
You are an object detection reviewer. You receive one image, a list of class names, and candidate detections produced by an ensemble of detectors (ids p1, p2, ..., drawn on the second image and listed with class, box and detector score). Your job: produce the final detections, i.e. for every object in the image that belongs to one of the classes, a bounding box, a class label and a confidence score.

How you are scored: COCO mAP (box IoU 0.50 to 0.95, averaged over classes). Therefore:
- every instance counts, including small, partly hidden or cut-off ones; one box per object;
- boxes must be tight;
- scores only rank detections: an extra low-score box costs little, a missed object costs a lot, a confident wrong box costs more;
- a box with the wrong class label is both a miss and a false positive.
The detector scores are poorly calibrated: many confident candidates are background or duplicates, and some correct ones have low scores. Your main value is a better confidence for each candidate.

Tools (all coordinates are pixels [x0, y0, x1, y1] of the image you were shown):
- detect: SAM 3, an open-vocabulary detector prompted with short noun phrases, to find objects the candidates missed.
- zoom: look closer at a region.
- show_boxes: see candidates or detector boxes (by id) or your own boxes drawn on the image.
- submit: your final answer. Call it exactly once, at the end.

The class names come from an annotation project: they may be jargon, abbreviations, codes, misspelled, in another language, or overlap (e.g. 'note' and 'notes'). Work out from the image and the names what each class most likely means.

Suggested procedure (adapt it to the image):
1. Compare the candidates with the image. Zoom or show_boxes where you cannot judge.
2. If objects are missing, call detect (with a region for small objects) or add your own boxes.
3. Submit, in 'ids', EVERY candidate you judge to be an object of a class, with the right class label and your own confidence (0 to 1): high for clear objects, low (0.05 to 0.3) for doubtful ones; do not drop plausible candidates. Leave out duplicates and clear background. Candidates you leave out are kept by the pipeline at a very low score, and candidates beyond the listed ones are kept at a reduced score, so focus on ranking what you see. Add missed objects as detector ids or your own boxes with a confidence.

Budget: at most 12 tool calls besides submit, and few turns: make independent calls in the same turn. Be brief in your reasoning and do not narrate. Never finish without calling submit.
```

C2 user message (`user_c2_v1.txt`):

```text
Image size: {width}x{height} pixels.
Classes ({n_classes}): {classes_json}
Candidate detections ({n_prior}; id, class, box, detector score):
{prior_list}
Review the candidates, find missed objects, then call submit.
```

`{prior_list}` holds `five`'s top 40 candidates as lines `p1, <class>, [x0,y0,x1,y1], <score>`.

## 5. Context per image

- the system prompt and the tool descriptions;
- the image, resized to a long side ≤ 1568;
- the class names, in the dataset's order;
- C2 only: the 40 candidates (the system prompt also mentions them drawn on a second image);
- then the agent's own tool results: detector box lists, zoom crops, overlays.

## 6. Calibration

**Claude (Sonnet), on dev10:**

- C1: prompt v1 45.5 → v2 **49.3** (v2 = "always detect first, keep queries to min_score 0.05").
  v2 was frozen.
- C2: v1 **53.7** vs v2 52.6. v1 was frozen.
- Merge factors: flat on dev10, frozen at 0.3 / 0.1.
- Dev10 references: SAM 3 40.7, `five` 36.3 (n = 10, noisy).

**Qwen3.6-35B, on dev50 (8 variants):**

| Variant | dev50 mAP |
|---|---:|
| C1 plain | 21.68 |
| C1 thinking (temp 0.6, max 8192 tokens) | **27.26** |
| C1 b-variants | 23.79 / 26.40 |
| C2 raw | 29.73 |
| C2 thinking | 20.93 |
| C2 b-variants | 23.07 / 18.87 |
| C2 merged | 33.30 |

- Dev50 references: SAM 3 21.31, `five` 31.05.
- Frozen: C1 thinking, C2 plain.

**GPT:**

- Prompts reused from Claude, with no separate calibration. Effort medium.
- The first dev10 run was void (a wrong default model name).

## 7. Eval data (mini-test subsets with partial coverage)

| Agent | Coverage |
|---|---|
| Claude | stopped by the owner: C1 187/200 mt2 images (92 datasets), C2 183/200 |
| GPT | stopped by the ChatGPT usage limit: C1 61, C2 56 audited images; scored on 56 images, 28 datasets |
| Qwen C1t | complete on mt5 (500) and mt2 (200) |
| Qwen C2 | stopped at 191/500 mt5 images (39 datasets) when its GPU job ended |

- For Qwen C2, the raw predictions file was not written, so only the merged score exists. It was
  computed from `records.jsonl`.
- Every agent is compared only with references scored on exactly the same images (lists in
  `agent_c/lists/`).

## 8. Results

| Agent | Variant | Images (datasets) | Agent mAP | `five` same images | SAM 3 same images | median ds | # ds < 1 |
|---|---|---|---:|---:|---:|---:|---:|
| Claude Sonnet 5.5 | C1 from scratch | mt2: 187 (92) | **35.64** (AP50 54.85) | 30.93 | 23.45 | 29.5 | 9 |
| Claude Sonnet 5.5 | C2 reviews `five`, merged | mt2: 183 of the same | **37.49** | 30.93 | 23.45 | 36.3 | 5 |
| GPT-5.6 | C1 from scratch | mt2: 56 (28) | 42.36 (AP50 66.32) | 40.54 | 28.24 | 36.8 | 1 |
| GPT-5.6 | C2 raw | same 56 | 43.53 | 40.54 | 28.24 | | |
| GPT-5.6 | C2 merged | same 56 | **47.16** | 40.54 | 28.24 | 42.3 | 0 |
| (Sonnet on the GPT images) | C1 / C2 merged | same 56 | 42.89 / 43.74 | 40.54 | 28.24 | | |
| Qwen3.6-35B-A3B (open) | C1t from scratch (thinking) | mt5: 500 (100) | 23.49 (AP50 37.79) | 27.91 | 20.19 | 15.1 | 10 |
| Qwen3.6-35B-A3B (open) | C1t, mt2 | mt2: 200 (100) | 26.27 | 31.30 | 23.51 | | |
| Qwen3.6-35B-A3B (open) | C2 merged | mt5: 191 (39) | 37.81 | 36.87 | 26.32 | 33.6 | 0 |
| (Qwen C1t on the C2 images) | | same 191 | 33.21 | 36.87 | 26.32 | | |

Results are in `results/agentC_*` and `results/agent_gptsub_*`. The distribution columns come from
`report/dist_docs.json`.

**Main points:**

- Sonnet C1 is **+4.7 over `five` and +12.2 over SAM 3** on the same 187 mt2 images, while using
  SAM 3 as its only detector.
- C2 adds about +1.9 over C1.
- The GPT subset (56 images) is far too small to rank GPT against Sonnet. It only shows that the
  GPT agent works and is in the same range.
- The open Qwen agent is +3.3 over SAM 3 on mt5 but −4.4 below `five`. As a reviewer it reaches
  `five`'s level (37.8 vs 36.9, inconclusive).
- **On the same 187 images, the one-call fusion `five` + Sonnet (WBF) scores 38.6**, above both
  agents (FAILURES.md).

## 9. Behaviour (`records.jsonl`)

| Agent | Tool calls/image (incl. submit) | Main tools | Wall time/image | Tokens in / out per image |
|---|---:|---|---:|---|
| Sonnet C1 | 1.9 | 165 detect / 187 images; never zoom | 11 s | 15.7k / 0.55k |
| Sonnet C2 | 1.0 | submit only | 11 s | 13.6k / 0.65k |
| GPT C1 | 6.6 | 205 detect, 91 zoom, 47 show_boxes / 61 images | 39 s | 104k / 1.5k |
| GPT C2 | 6.5 | 176 zoom, 114 detect | 42 s | 86k / 1.8k |
| Qwen C1t | 4.9 | 943 detect, 737 zoom, 270 show_boxes / 500 images; 14 images never submitted | 84 s (32 parallel on 1 GPU) | – |
| Qwen C2 | 8.4 | (from `records.jsonl`, 191 images) | 58 s | – |

Example (notebook §4): on `electric-pylon-detection-in-rsi/test/133`, SAM 3 finds nothing above
0.05 for "pylon".

- Sonnet makes one detect call and then submits **its own** four boxes.
- GPT makes 15 tool calls, 7 of them zooms: it runs detect on the four image quadrants, zooms, then submits.
- Both get 4/4 true positives at IoU 0.5, where `five` gets 2/4.

## 10. Failure modes

1. **C1 keeps few boxes.**
   - Sonnet C1 has 9.3 boxes per image and drops most SAM 3 boxes.
   - Its ranking is good (oracle score +1.8), but its recall is 60%, against 75% for `five`. It
     behaves like the MLLM alone.
2. **Strong agents barely use their tools.**
   - Sonnet makes about 1 detect call and never zooms.
   - GPT and Qwen zoom a lot, without a clear gain.
   - The value lies in the model's judgement of candidates, not in tool use: C2, a pure reviewer
     that makes about 1 tool call, beats C1, which searches.
3. **The open agent is unreliable.**
   - Qwen C1t never submitted on 14/500 images (for example `water-meter/test/31`, ufba-425).
   - It emits about 10× more background boxes than the frontier MLLMs (1.63 vs 0.17 per GT box).
4. Box conventions and code names stay hard: there are no examples to learn the convention from.

## 11. Cost (API-equivalent)

| Run | Cost |
|---|---|
| Sonnet C1 | about $0.021/image ($3.87 for 187 images) |
| Sonnet C2 | about $0.025/image |
| GPT | subscription, about 100k input tokens/image |
| Qwen + SAM 3 | 1 B200 |

## 12. Pending / to refresh

The Claude agents were stopped by the owner. No new agent run is planned in this round.

Workstream A's box tightening may be applied to the agents' own boxes; see `../../ws/A.md`.
