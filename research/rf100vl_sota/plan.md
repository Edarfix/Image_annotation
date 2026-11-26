# Plan (2026-10-31)

## Principles

- **Cache proposals once, iterate on CPU.** Each detector runs once per split with a low score
  threshold. It writes raw boxes, scores and labels to `$OVANNOT_CACHE/sota/<model>/<dataset>/<split>.jsonl`.
  Fusion, verification inputs and evaluation then run on CPU.
- **Same protocol everywhere.** Evaluation uses `ovannot.eval.detection` (COCO mAP at
  maxDets 500, one dataset at a time, then mean over 100 and per domain).
- **Dev / test.**
  - Zero-shot: global settings only, tuned on the 5 dev datasets' `valid` splits (D3).
  - Few-shot: each dataset's own 10-shot `valid` split may select checkpoints (as FT-FSOD).
    Global hyper-parameters are tuned on the dev datasets only.
- **Reproduce before improving.** SAM 3 and MM-GDINO-L zero-shot on the full test must land
  near 15.2 / 15.7. That also validates our evaluation (Q4).

## Phases

| Phase | What | GPU-h (est.) |
|---|---|---:|
| A | Batched offline proposers (SAM 3, MM-GDINO-L) on valid+test of all 100; reproduce 15.2 / 15.7 | 6 |
| B | Zero-shot top: SAM 3 + MM-GDINO-L fusion (WBF) → MLLM verifier (P(yes) logprob) re-scoring; LLM-expanded class names (from names only); tiling for small objects | 30 |
| C | Few-shot: per-dataset fine-tuning of MM-GDINO-L (FT-FSOD recipe), then of SAM 3 if time | 40 |
| D | Few-shot top: fine-tuned detectors + few-shot verifier (exemplar crops in context) + TTA + WBF | 40 |
| E | Efficient: smallest models that hold up (MM-GDINO-T/B, RF-DETR-S/M fine-tuned 10-shot; small MLLM verifier, e.g. Qwen3-VL-4B/8B) | 25 |
| reserve | | ~60 |

## Order of work

1. Container check (torch, transformers, pycocotools on aarch64); batched SAM 3 + MM-GDINO
   proposal scripts; GPU-hour tracker.
2. Phase A on dev (minutes), then on all 100 test sets.
3. Phase B on dev; freeze the global settings; one test run.
4. Phases C–E.

## Ideas parked (need the owner, see question.txt)

- Transductive self-training on unlabelled test images (pseudo-labels). Likely a gain, but a
  separate setting.
- Annotator instructions (need a Roboflow key).
- External API MLLMs (Mistral Large 4) as verifiers: public data only, costs tracked.
