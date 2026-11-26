# The story so far (short version for the owner)

Newest first. The details are in `report/REPORT_FULL.md`, `TEAM.md` and `ws/*.md`.

## 2026-11-21 12:40: GPT agent finished (all 200 mt2 images)

| Pipeline (mt2, 200 images) | mAP |
|---|---:|
| `five` | 31.3 |
| GPT agent from scratch (C1) | 33.7 |
| GPT as reviewer of `five`'s boxes, merged (C2) | **39.6** |
| Best cheap fusion (27.35 on the full test), same images | 37.3 |

- The GPT reviewer is the best agent so far. On the 187 images Sonnet also did, GPT C2 scores 38.8
  and Sonnet C2 37.5.
- Against the cheap fusion, its +2.3 is within mt2 noise (3 points). The agent costs about 100k
  tokens per image.

## 2026-11-21 ~02:00: new full-test best, 27.3 mAP (was 24.1)

- **Recipe:** `five` (detectors) + three cheap MLLMs fused by WBF: Qwen3.5-122B (open), Mistral L4
  and GLM 5.3 (API). It uses the new prompt (class names as a JSON list) and weights frozen on
  dev. Its AP50 is 45.8.
- **Mistral L4 alone** with the new prompt scores 16.5 on the full test, above the published
  zero-shot best (15.7).
- **What didn't help:**
  - tiling dense images (+0.35, noise);
  - an MLLM re-scoring `five`'s boxes (+1.2 on dev, nothing once strong MLLM boxes are fused);
  - guided re-scoring (−1.25 on test).
- **Spend so far:** $88 of $200 paid API, 69 of 200 GPU-hours.
- Workstream B is finished. A (box tightening, verifier, distilled detector) is still running.

## 2026-11-21 00:15: restart after the quota pause

- Both workers (A and B) were stopped by the Claude 5-hour limit around 20:00. They have now been
  relaunched from where they stopped.
- **MLLM side (B):**
  - The prompt fix (class names as a JSON list) brings back the datasets that were at 0, for
    example peixos-fish (0 → 27) and orgharvest (0 → 11).
  - Sonnet alone on mt5 goes from 29.7 to 30.8.
  - `five` + Sonnet v2 + Mistral L4 gives **37.2 on mt5**, the best of the round (was 35.9). The
    gap is too small to be sure on mt5.
- **GPT agent:** it hit the ChatGPT limit again, at 117 (C1) and 110 (C2) of 200 images. It
  resumes automatically at about 01:05 on a fresh SAM 3 server (job 180505).

## 2026-11-20 17:30: documentation with images is ready

- `results/README.md` explains everything that was done.
- `results/methods/*.md` has one page per method group.
- `results/notebooks/00_overview` … `07_failure_modes` are 8 executed notebooks that show
  predictions against ground truth on test images, with images of each failure mode.
- Rebuild with `results/notebooks/build.py`.
- Still missing: the improvements of A and B, which will be added when they report.

## 2026-11-20 evening: improvement round started

- **Your ask:**
  - improve the methods recursively;
  - keep a full trace for future agents;
  - give results as a markdown plus notebooks with images.
- **The team:** three workstreams in parallel.
  - A: GPU-only levers (box tightening, verifier, distillation).
  - B: MLLM levers (prompt fix, tiling, MLLM re-scoring, Mistral L4 on the full test).
  - C: documentation and notebooks.
- The GPT agent resumes as soon as its SAM 3 server gets a GPU (the cluster is full).

## 2026-11-20 afternoon: what fails

- **Detectors vs MLLMs:**
  - detectors find the objects but rank them badly;
  - frontier MLLMs rank well but find only about half the objects, with loose boxes.
- **Fusion:** detectors + an MLLM is the best combination so far.
- **Agents:** they add little over that fusion.
- **Prompt bug:** class names sent as one string make whole datasets drop to 0 for some models.

## 2026-11-19/20: benchmark done

- **Best zero-shot on the full test:** 24.1 mAP (published best: 15.7).
- **Limits, in order:** ranking (45 mAP with perfect scores), box conventions, class names, then
  recall.
