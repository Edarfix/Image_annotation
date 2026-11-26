# Zero-shot object detection on RF100-VL: pipelines and limits (one-page summary, 2026-11-21)

**Task.** RF100-VL is a benchmark of 100 public detection datasets (14,446 test images) in 7
domains, including aerial, documents, industrial and medical/lab. Zero-shot means the model gets
only the image and the dataset's class names. Metric: COCO mAP (official protocol). All tuning
was done on 5 held-out dev datasets.

**Pipelines compared:**

- open detectors (SAM 3, MM-Grounding-DINO) and their fusion;
- multimodal LLMs (MLLMs) that output boxes in one call:
  - Claude Sonnet/Opus 5.5;
  - GPT-5.6;
  - GLM 5.3;
  - Mistral Large 4;
  - open Qwen models;
- detector + MLLM fusion;
- sandboxed agents (Claude, GPT, open Qwen) that call SAM 3, zoom and box-overlay tools;
- distillation into one small detector.

| Pipeline (full test, 100 datasets) | mAP | GPU-s / image |
|---|---:|---:|
| Best published zero-shot (MM-GDINO-L) | 15.7 | – |
| SAM 3 | 15.4 | 0.10 |
| SAM 3 + LLM-rewritten class names | 18.7 | 0.15 |
| Fusion of 5 detector sources (`five`) | 21.6 | 0.84 |
| `five` + open Qwen3.5-122B boxes | 24.1 | 1.50 |
| `five` + Mistral Large 4 (API, ≈ $0.004 / image) | 25.8 | 0.84 |
| **`five` + Qwen-122B + Mistral Large 4 + GLM 5.3** | **27.3** | 1.50 |
| *10-shot reference (ours / published)* | *41.0 / 41.9* | – |

The expensive MLLMs and agents were measured on a 500- or 200-image mini-test (5 or 2 images per
dataset), with `five` as the reference on the same images:

| Mini-test (mt5, 500 images) | mAP | Gain over `five` |
|---|---:|---:|
| `five` | 27.9 | – |
| Claude Sonnet 5.5 alone (one call per image) | 29.7 | +1.8 |
| `five` + Claude Sonnet 5.5 | **35.9** | **+8.0** |
| `five` + Mistral Large 4 / GPT-5.6 / Qwen-122B | 33.9 / 31.4 / 31.7 | +6.0 / +3.5 / +3.8 |

Mini-test scores run higher than the full test and only rank pipelines against each other.

Agents on the mt2 mini-test (2 images per dataset):

- The Claude Sonnet agent with SAM 3 tools scores 35.6, against 30.9 for `five` and 23.5 for
  SAM 3 on the same 187 images.
- As a reviewer of `five`'s candidates, it scores 37.5.

**Main findings**

1. **New zero-shot best on the full test: 27.3 mAP, against 15.7 published.**
   - No labels; the fusion weights were tuned on the dev datasets.
   - With open models only it scores 24.1.
   - Mistral Large 4 alone scores 16.5.
2. **The benchmark is far from saturated; ranking is the bottleneck.** Oracle studies on our own
   predictions:
   - re-scoring the boxes we already produce would give 45.0 mAP (more than 10-shot);
   - also fixing box extent would give 83.7.
   - The limits, in order:
     1. **ranking**: about 39 false positives per true object;
     2. **annotation conventions**: what part of an object is boxed;
     3. **class naming**: code-like names such as `L1-L2` or tooth numbers score 0.2 AP;
     4. **recall**: 86% of objects are already found by some source.
3. **Frontier MLLMs are most useful as a second opinion, not as standalone detectors.** Fused
   with the detectors, they add 3 to 8 mAP, mostly through better ranking.
   - The best agent is a reviewer that re-scores candidates. Strong models barely use the tools.
   - Gains are largest on documents and lab images, where reading names and text matters.
4. **Hardest domains: lab imaging and industrial**, at 4–18 mAP zero-shot against 25–44 with
   10 shots.
5. **Cost-efficiency:**
   - SAM 3 + LLM-rewritten names gives 18.7 mAP at 0.15 GPU-s per image;
   - adding an MLLM costs about $0.004 per image through the Mistral API, or 0.7 GPU-s with an
     open 122B model.

**Limitations.**

- Claude and GPT runs were limited by subscription quotas, so those results cover partial
  mini-tests.
- A crop-level MLLM verifier (+4 mAP on dev) and the distilled single-model detector are not yet
  scored on the full test.

**Next.**

- Finish the verifier and SAM 3 box tightening.
- Study dataset-agnostic box-convention cues, the largest remaining gap to few-shot.

Resources used: 69 of 200 GPU-hours and $88 of $200 in paid API.
