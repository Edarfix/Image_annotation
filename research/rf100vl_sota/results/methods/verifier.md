# Verifiers: re-scoring `five`'s candidates

This page covers two verifiers:

- the Qwen3.5-122B **crop verifier**, which re-scores `five`'s boxes;
- workstream B's MLLM **set-verifier**, pending.

Notebook with images: [`../notebooks/04_verifier.ipynb`](../notebooks/04_verifier.ipynb).
Source: `report/REPORT_FULL.md` §3.7, `LOG.md` (2026-11-02, 2026-11-20).

The verifier targets the largest limit of the task, **ranking**:

- Re-scoring `five`'s own boxes with an oracle gives 45.0 mAP on the full test, against 21.56.
- The correct boxes exist but are buried under about 39 background false positives per
  ground-truth box (`analysis/ANALYSIS.md`).

## 1. Crop verifier: how it works

Scripts: `scripts/sota/verify.py`, then `scripts/sota/rescore.py`.

1. Take the top 30 boxes of each image from `five`. For each box, Qwen3.5-122B-A10B (vLLM, 2 B200)
   sees a crop around the box, with the box drawn in red, and answers a yes/no question.
2. P(yes) is computed from the first-token logprobs.
3. The new score is **s^0.75 · p^0.25**. Boxes beyond the top 30 get p_rest = 0.05.
   - This is `rescore.py --combine geo --alpha 0.25 --p-rest 0.05`.
   - All boxes are then re-sorted by the new score.

## 2. Prompt (verbatim)

`scripts/sota/verify.py`, constant `QUESTION_DESC`:

```text
The red rectangle marks one region of an image. Is the object inside the red rectangle a "{name}" ({desc})? Answer with yes or no.
```

- `{name}` = the box's raw class name.
- `{desc}` = the Mistral-expanded phrases of that class, joined by `"; "` (from
  `name_expansions/mistral-large-4.json`, see [`detectors_fusions.md`](detectors_fusions.md)).
- Without expansions, the question is the same without the parenthesis (`QUESTION`).

## 3. Context per box, tools, sandbox

- **Per question:** one crop of the test image with one red rectangle, plus the question. That is
  all.
- **Not in context:** no other boxes, no dataset name, no labels, no other images.
- No tools. A local vLLM server.

## 4. Calibration (dev)

- α in {0, 0.25, 0.5, 0.75, 1} × p_rest in {0, 0.05, 0.2}, grid on dev. Chosen: α 0.25, p_rest
  0.05.
- K = 30 boxes per image.

## 5. Eval data and results

| Pipeline | dev mAP (472 images) | JSON |
|---|---:|---|
| `five` | 20.35 | `fz_five_dev_valid` |
| `five` + 122B verifier | **24.35** (+4.0) | `zs_top_q122_dev_valid` |
| `five` + Qwen 122B boxes (W 1), no verifier | 23.74 | `B_five_plus_q122_dev_valid` |
| verifier + Qwen 122B boxes (W 1) | **25.16** | `B_top_plus_q122_dev_valid` |

**Test: no number.**

- The 122B vLLM engine kept dying (RPC / shm-broadcast timeouts).
- The 9B engine hung with requests running at 0 tok/s.
- This happened across 6 jobs on 2026-11-19/20, despite `--enforce-eager`,
  `--disable-custom-all-reduce`, no prefix caching and a watchdog.
- Coverage reached: 72/100 test datasets for 122B on `five`, and 73/100 for 9B on `eff3`.

**The earlier test run (2026-11-02) was void.**

- 84% of its P(yes) values were exactly 0.5, the silent fallback after engine deaths.
- `verify.py` now fails loudly instead.
- The 83 corrupt files were deleted.
- `cache/sota/fused/five_q122/*/test.jsonl` dates from that run. **It must not be used.** The
  notebook recomputes the re-scoring from `fused/five` and the clean
  `verify/q122_five_desc/*/test.jsonl`.

**Distribution:** not available, since there is no full-test or mini-test score.

**Diagnostic** (notebook §3; computed from caches; not a metric): P(yes) separates true positives
from false positives among `five`'s top 30, but with a wide overlap.

## 6. Failure modes

- **Limited reach.** It only re-ranks the top 30 boxes, so true boxes ranked lower stay buried. It
  cannot fix box extent: the box is judged, not refined.
- **Code-like names.** The question is only as good as `{desc}`. ufba-425's tooth numbers are
  described as traffic signs by the name expansion.
- **Fragile serving.** Tensor-parallel vLLM on 2 B200s for hours of one-token requests was not
  stable here.

## 7. Cost

- One one-token request per box: 30 per image.
- About 15 GPU-h were spent on test retries, mostly lost to engine deaths (REPORT_FULL §6).

## 8. MLLM set-verifier (workstream B): dropped in round 2

- **How it works:** one call per image. The image is sent with `five`'s top K boxes drawn as
  numbered coloured boxes. The MLLM returns a probability per candidate, which is combined with
  the detector score (`mllm_setverify.py`).
- **Prompt:** `scripts/sota/prompts/mllm_setverify_v1.json`.
- **Round-1 dev50 results:**
  - Sonnet: 33.77 vs `five` 28.29 (linear combination, K 30, α 0.5, p_rest 0.05);
  - GLM 5.3f: 30.00.
  - Source: `ws/B.md`.

**Round-2 verdict (`../../ws/B.md`): dropped.**

- Mistral L4 v2 set-verifier (`--effort low`, $0.012/image), dev50: `five` 28.36 → 30.55.
  - Stacked with ML4 boxes: 33.98 vs 32.80 (+1.2).
  - On top of `five` + Sonnet + ML4 boxes: 42.61 / 43.30 vs 44.02 without. It no longer stacks once
    strong MLLM boxes are fused.
- With default effort, ML4 spent its whole token budget reasoning on 16 of 37 calls.
- The full test would cost about $175. It was not run on mt5 or test.

Prompt (`user` key, verbatim):

```text
The image shows {k} numbered candidate boxes proposed by an automatic object detector for the categories: '{names}'. Each box is drawn in colour with its number at its top-left corner. Candidates (number. proposed category [x1, y1, x2, y2] in pixels of this {w} x {h} image):
{lines}
For each candidate, estimate the probability that it is a correct detection: the box tightly encloses one whole instance of its proposed category. It is wrong if it is on background or on another kind of object, if the category is wrong, if it covers several instances or only part of one, or if it is much too large or too small. Answer with a JSON list of {"id": <number>, "p": <probability from 0 to 1>}, one entry per candidate, in order.
```

## 9. Pending / to refresh

- **Workstream A:** finish the 122B crop verifier on the test set with a serving setup that does
  not die.
- **Workstream B:** set-verifier dropped (§8).

Their results will appear in the notebook's "Pending" cell after a rebuild. This page will be
refreshed. Notes: `../../ws/A.md`, `../../ws/B.md`.
