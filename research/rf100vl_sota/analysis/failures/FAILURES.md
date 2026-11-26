# Failure modes of the MLLM, agent and fusion pipelines (2026-11-20)

Script: `scripts/sota/analysis/failures.py`. It applies the oracles and TIDE-style error counts
of `analyse.py` to an image subset, so that mini-test pipelines can be compared with the
detectors on exactly the same images. Outputs: `mt5.json` (500 images) and `mt2sonnet.json` (the
187 mt2 images of the Claude agent). Values are means over datasets; the mini-test inflates
mAP. The parser check uses the production `parse()` / `norm()` of `mllm_detect.py` on the
cached raw answers.

## mt5, 500 images

| Pipeline | mAP | AP50 | Oracle label | Oracle score | Background FP per GT | Boxes/img | Size ratio top-10/GT | Same-class recall@0.5 (top-100) | @0.75 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SAM 3 | 20.2 | 32.1 | 32.8 | 35.1 | 37.0 | 232 | 1.20 | 51.9 | 36.7 |
| `five` | 27.9 | 42.4 | 36.3 | **50.0** | **109** | 468 | 1.59 | 73.8 | 52.8 |
| Sonnet alone | 29.7 | 47.5 | 35.5 | **31.5** | 0.17 | **5.8** | 1.20 | **51.5** | 35.5 |
| GPT-5.6 alone | 20.7 | 37.8 | 26.3 | 23.2 | 0.48 | 8.7 | 1.11 | 43.6 | 22.0 |
| Mistral L4 alone | 22.3 | 38.1 | 29.4 | 26.8 | 0.35 | 8.4 | 1.02 | 46.4 | 28.6 |
| GLM 5.3f alone | 17.3 | 32.3 | 21.7 | 19.7 | 0.39 | 6.6 | 1.55 | 37.1 | 19.6 |
| Qwen 122B alone | 22.2 | 35.8 | 29.2 | 25.9 | 0.65 | 9.9 | 1.29 | 44.2 | 29.1 |
| Qwen 35B agent (C1t) | 23.5 | 37.8 | 30.7 | 29.2 | 1.63 | 19.2 | 1.11 | 50.3 | 34.2 |
| `five` + Sonnet | 35.9 | 56.2 | 43.0 | 50.6 | 108 | 464 | 1.30 | 78.0 | 55.3 |
| `five` + Mistral L4 | 33.9 | 52.6 | 41.7 | 51.4 | 108 | 465 | 1.24 | 78.6 | 54.6 |
| `five` + Qwen 122B | 31.7 | 47.8 | 39.5 | 50.6 | 108 | 465 | 1.30 | 75.7 | 53.6 |

## mt2 subset of the Claude agent (187 images, 92 datasets)

| Pipeline | mAP | AP50 | Oracle label | Oracle score | Boxes/img | Recall@0.5 | Recall@0.75 |
|---|---:|---:|---:|---:|---:|---:|---:|
| SAM 3 | 23.4 | 37.0 | 37.0 | 35.5 | 230 | 52.8 | 37.7 |
| `five` | 30.9 | 46.2 | 39.5 | 51.1 | 466 | 75.3 | 53.3 |
| Sonnet, one call | 31.7 | 49.8 | 37.4 | 32.6 | 6.1 | 51.3 | 35.6 |
| Sonnet agent C1 (SAM 3 tools) | 35.6 | 54.8 | 40.9 | 37.4 | 9.3 | 59.7 | 40.8 |
| Sonnet agent C2, merged with `five` | 37.5 | 57.7 | 44.6 | 51.2 | 466 | 77.9 | 55.1 |
| **`five` + Sonnet, one call (WBF)** | **38.6** | **59.7** | 45.5 | 51.5 | 461 | 79.1 | 55.0 |

## Failure modes

1. **Detectors and MLLMs fail in opposite ways.**
   - `five` has the boxes but ranks them badly. Recall is 74%, with 109 background false
     positives per ground-truth box. Perfect ranking would lift it from 27.9 to 50.0.
   - A frontier MLLM ranks well but proposes few boxes, and loose ones. Sonnet gives 5.8 boxes
     per image, misses about half the objects (same-class recall 51.5%), and perfect ranking
     would add only +1.8.
   - Fusion takes the recall of `five` and part of the MLLM's ranking. It closes about 1/3 of
     `five`'s ranking gap (27.9 → 35.9, against 50).
2. **Boxes are not tight enough** (AP50 − mAP of about 20 points everywhere; recall drops by about
   20 points from IoU 0.5 to IoU 0.75).
   - Where Sonnet loses most to `five`, the cause is localisation, not finding the object:
     - football players: recall 94% but AP75 28.6, against 87.6 for `five`;
     - signatures: AP50 76 vs 94;
     - wildfire smoke, grapes.
   - MLLM boxes are estimated by eye; detector boxes are tighter.
3. **Box conventions.** The top boxes of `five` are 1.6× the ground-truth size, against about 1.1–1.2
   for the MLLMs, which read the class names better:
   - Where the MLLMs win big, `five` boxes the wrong extent or concept: electric pylons (five 5.6
     → Sonnet 30.9), water meter (1.4 → 34.1), stomata (8.7 → 39.5).
   - The same holds where the right object is found but mislabelled: mahjong (5.0 → 45.4),
     actions (12.0 → 46.1).
4. **Dense images: the MLLM misses more.**
   - On the quarter of datasets with the most objects (about 21 per image), Sonnet alone ties
     `five` (23.7 each) and misses 57% of the ground truth.
   - On sparse datasets it is +2.2 over `five`.
5. **Prompt format bug.**
   - The prompt joins the class names into one quoted string (`'peix, taca'`).
   - On a few datasets the models answer the joined string as a single label, which is then
     dropped: orgharvest (all models), peixos-fish (Sonnet: 0 mAP), train, stomata-cells,
     canalstenosis, water-meter (Qwen3-VL).
   - Overall only 0.3–3.9% of answer boxes are lost to invalid labels, but whole datasets go to 0.
   - Fix: send the names as a JSON list. This needs a re-run.
6. **An agent adds little over a one-call fusion.**
   - On the same 187 images, the simple WBF of `five` with one Sonnet call scores 38.6. The C2
     reviewer agent scores 37.5 and the C1 agent 35.6.
   - C1 behaves like the MLLM alone: 9.3 boxes per image, good ranking (oracle score +1.8), and a
     recall of 60% against 75% for `five`. It drops most SAM 3 boxes.
   - The open Qwen agent did not submit on 14 of 500 images, and emits 10× more background
     boxes than the frontier MLLMs.
7. **Hopeless datasets** (every pipeline below 5 mAP on mt5): canalstenosis, jellyfish, l10ul502,
   nih-xray, train, xray.
   - These are mostly medical/x-ray images.
   - Most of them reach 12–32 mAP with oracle scores, so the objects are partly found but cannot
     be told apart from the background without domain knowledge.
   - canalstenosis gets 0 even with oracles: nothing is found.

## Ranked levers (expected gain, cost)

1. **Better scoring of the dense candidate list** (gap from 38.6 to 51.5 for `five` + Sonnet):
   - finish the crop verifier (+4.0 on dev, GPU only);
   - an MLLM *set-verifier* that scores `five`'s top-K boxes per class in one call per image.
2. **Box tightening:** send each MLLM box to SAM 3 as a box prompt and keep SAM 3's tight box. The
   same idea applies to the agent's own boxes. It could recover part of the 20-point AP50 − mAP
   gap. GPU only.
3. **Fix the class-name format in the MLLM prompt** (JSON list). It recovers 1–6 datasets per
   model.
4. **Dense images:** tile the image (2×2) for the MLLM call when the detectors return many
   boxes.
5. **Agent:** give it `five`'s candidates (C2) and require a score for every candidate, rather
   than more tools. Tool use did not help.
