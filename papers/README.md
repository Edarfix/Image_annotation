# Papers

The papers this project builds on, one PDF each in this folder (git-ignored: fetch them again
from the arXiv links below). Checked on 2026-12-04 against the PDFs and the arXiv metadata;
venues were checked online. Papers with an RF100-VL number come first.

- **Date:** the month of the venue where the paper was published, or, if it is not published, the
  month of its first arXiv version.
- **RF100-VL:** mean mAP@[.5:.95] over the 100 test datasets, as claimed in the paper
  (zero-shot = class names only; 10-shot = the official few-shot split; full = all training
  images). RF20-VL is a 20-dataset subset, not comparable with RF100-VL.

| Paper | Date | Venue | RF100-VL (claimed) | PDF |
|---|---|---|---|---|
| [Roboflow100-VL](#rf100vl) | 2025-12 | NeurIPS 2025 D&B | benchmark; best 0-shot 15.7, 10-shot 33.6 | `rf100vl_2505.20612v4.pdf` |
| [SAM 3](#sam3) | 2026-04 | ICLR 2026 | 15.2 / 36.5 / 61.6 (0-shot / 10-shot / full) | `sam3_2511.16719v2.pdf` |
| [FT-FSOD](#ft_fsod) | 2026-06 | CVPR 2026 | 41.9 (10-shot) | `ft_fsod_2603.28182v1.pdf` |
| [RF-DETR](#rf_detr) | 2026-04 | ICLR 2026 | 57.8–63.5 (full) | `rf_detr_2511.09554v2.pdf` |
| [DetPO](#detpo) | 2026-09 | ECCV 2026 | RF20-VL only: 26.3 (10-shot) | `detpo_2603.23455v2.pdf` |
| [Grounding DINO](#grounding_dino) | 2024-09 | ECCV 2024 | none in the paper | `grounding_dino_2303.05499v5.pdf` |
| [MM-Grounding-DINO](#mm_grounding_dino) | arXiv 2024-01 | preprint | none in the paper | `mm_grounding_dino_2401.02361v2.pdf` |
| [OWLv2 / OWL-ST](#owl_st) | 2023-12 | NeurIPS 2023 | none in the paper | `owl_st_2306.09683v3.pdf` |
| [Qwen3-VL](#qwen3_vl) | arXiv 2025-11 | technical report | none in the paper | `qwen3_vl_2511.21631v2.pdf` |
| [Rex-Omni](#rex_omni) | 2026-06 | CVPR 2026 | none | `rex_omni_2510.12798v1.pdf` |
| [LAOD](#laod) | arXiv 2025-07 | preprint | none | `laod_2507.10844v2.pdf` |
| [MQADet](#mqadet) | 2026-01 | Scientific Reports | none | `mqadet_2502.16486v2.pdf` |
| [SAM3-I](#sam3_i) | 2026-07 | ACL 2026 | none | `sam3_i_2512.04585v4.pdf` |
| [MedSAM3](#medsam3) | arXiv 2025-11 | preprint | none | `medsam3_2511.19046v2.pdf` |
| [EfficientSAM3](#efficientsam3) | arXiv 2025-11 | preprint | none | `efficientsam3_2511.15833v1.pdf` |
| [Colon-Bench](#colon_bench) | 2026-09 | MICCAI 2026 | none | `colon_bench_2603.25645v3.pdf` |
| [IndoorCrowd](#indoorcrowd) | 2026-06 | CVPR 2026 Workshops | none | `indoorcrowd_2604.02032v1.pdf` |
| [AURA](#aura) | arXiv 2026-01 | preprint | none | `aura_2602.02564v1.pdf` |
| [Label Imitation Game](#label_imitation_game) | 2026-09 | ECCV 2026 | none | `label_imitation_game_2606.30875v1.pdf` |
| [LLM-guided fusion for layout](#llm_fusion_layout) | 2026-06 | CVPR 2026 | none | `llm_fusion_layout_2511.08903v2.pdf` |
| [DeepEyes](#deepeyes) | 2026-04 | ICLR 2026 | none | `deepeyes_2505.14362v3.pdf` |
| [LFPC](#lfpc) | 2026-06 | CVPR 2026 | none | `lfpc_2603.27494v2.pdf` |

## Papers with RF100-VL numbers

<a id="rf100vl"></a>
### Roboflow100-VL: A Multi-Domain Object Detection Benchmark for Vision-Language Models
[arXiv:2505.20612v4](https://arxiv.org/abs/2505.20612v4) · NeurIPS 2025 Datasets & Benchmarks (2025-12) · first on arXiv 2025-05
- **Idea.** A benchmark of 100 detection datasets from Roboflow Universe in 7 domains, with
  concepts rare in VLM pre-training. Each class comes with a few visual examples and annotator
  instructions.
- **Experiments.** Zero-shot, 10-shot, semi-supervised and fully supervised: Detic,
  GroundingDINO, OWLv2, MQ-GLIP, Qwen2.5-VL-72B, Gemini 2.5 Pro, YOLOv8/v11. Also reports the CVPR
  2025 few-shot challenge, run on the 20-dataset subset RF20-VL.
- **RF100-VL (Tab. 2).** Zero-shot: GroundingDINO 15.7 (best), OWLv2 13.6, Gemini 2.5 Pro 11.6,
  Qwen2.5-VL-72B 5.6. 10-shot: fine-tuned GroundingDINO 33.6 (best), Detic 22.8. Fully supervised
  YOLOv8/v11: 54.9–56.5 (Tab. 1). RF20-VL challenge winner: 50.4, against 33.4 for the best
  baseline.

<a id="sam3"></a>
### SAM 3: Segment Anything with Concepts
[arXiv:2511.16719v2](https://arxiv.org/abs/2511.16719v2) · ICLR 2026 (2026-04) · first on arXiv 2025-11
- **Idea.** A detector-plus-tracker that finds, segments and tracks every instance of a concept
  given as a short noun phrase, image exemplars, or both. A separate "presence head" decides
  whether the concept is in the image at all. Trained with a data engine of 4M concept labels,
  including hard negatives.
- **Experiments.** The new SA-Co benchmark, COCO, LVIS, ODinW-13 and RF100-VL, video concept
  segmentation, and counting.
- **RF100-VL (Tab. 36–37).** 15.2 zero-shot, 36.5 10-shot (fine-tuned), 61.6 fully supervised.
  The same table lists Grounding DINO at 15.7 / 33.7.

<a id="ft_fsod"></a>
### A Closer Look at Cross-Domain Few-Shot Object Detection: Fine-Tuning Matters and Parallel Decoder Helps (FT-FSOD)
[arXiv:2603.28182v1](https://arxiv.org/abs/2603.28182v1) · CVPR 2026 (2026-06) · first on arXiv 2026-03
- **Idea.** Full fine-tuning of MM-Grounding-DINO-L on each dataset's few shots, with a
  plateau-aware progressive learning-rate schedule and a "hybrid ensemble decoder" (one shared
  layer followed by parallel decoder branches whose predictions are ensembled).
- **Experiments.** CD-FSOD, ODinW-13 (1/3/5/10-shot) and RF100-VL (10-shot), plus a mixed-domain
  test of robustness to out-of-distribution images.
- **RF100-VL (Tab. 3).** **41.9** at 10 shots, against 35.7 for SAM 3 and 33.6 for MM-GDINO-L.
  Its zero-shot column gives 15.7 for MM-GDINO-L, the same number the RF100-VL paper attributes
  to "GroundingDINO".

<a id="rf_detr"></a>
### RF-DETR: Neural Architecture Search for Real-Time Detection Transformers
[arXiv:2511.09554v2](https://arxiv.org/abs/2511.09554v2) · ICLR 2026 (2026-04) · first on arXiv 2025-11
- **Idea.** A light DETR with a DINOv2 backbone. Weight-sharing neural architecture search picks,
  for each target dataset, accuracy/latency trade-offs without retraining.
- **Experiments.** COCO detection and segmentation, and RF100-VL, all fully supervised, with
  latency measured under TensorRT.
- **RF100-VL (Tab. 4, 14), fully supervised.** From 57.8 (nano) to 63.3 (2x-large); 58.6 to 63.5
  with an extra fine-tuning step. Fine-tuned GroundingDINO-T gets 62.3. This setting uses all
  the training images, so it is not comparable with zero-shot or 10-shot.

<a id="detpo"></a>
### DetPO: In-Context Learning with Multi-Modal LLMs for Few-Shot Object Detection
[arXiv:2603.23455v2](https://arxiv.org/abs/2603.23455v2) · ECCV 2026 (2026-09) · first on arXiv 2026-03
- **Idea.** In-context visual examples often make MLLM detection worse than class names alone.
  DetPO instead optimises the text prompt without gradients, scoring candidate prompts on the
  few-shot images, and calibrates the confidence scores.
- **Experiments.** RF20-VL (the 20-dataset subset) and LVIS; Qwen3-VL-30B-A3B and Gemini 3 Pro,
  compared with GEPA, MIPROv2 and specialist detectors.
- **RF20-VL, not RF100-VL.** Qwen3-VL-30B-A3B goes from 11.9 to 21.6 with DetPO; Gemini 3 Pro from
  23.8 to 26.3 (26.4 in the caption). The best specialist detector, LLMDet, gets 17.2.

## Detectors and MLLMs used by the pipelines

<a id="grounding_dino"></a>
### Grounding DINO: Marrying DINO with Grounded Pre-Training for Open-Set Object Detection
[arXiv:2303.05499v5](https://arxiv.org/abs/2303.05499v5) · ECCV 2024 (2024-09) · first on arXiv 2023-03
- **Idea.** The DINO detector fused tightly with language (feature enhancer, language-guided
  query selection, cross-modal decoder), pre-trained on detection, grounding and caption data.
- **Experiments.** COCO, LVIS, ODinW and RefCOCO/+/g: 52.5 AP zero-shot on COCO and 26.1 mean
  AP zero-shot on ODinW.
- **RF100-VL.** Not in the paper, which predates the benchmark. The RF100-VL paper reports
  "GroundingDINO" at 15.7 zero-shot and 33.6 at 10 shots.

<a id="mm_grounding_dino"></a>
### An Open and Comprehensive Pipeline for Unified Object Grounding and Detection (MM-Grounding-DINO)
[arXiv:2401.02361v2](https://arxiv.org/abs/2401.02361v2) · not published, first on arXiv 2024-01
- **Idea.** An open-source re-implementation of Grounding DINO in MMDetection, with training
  code and wider pre-training data.
- **Experiments.** COCO, LVIS, ODinW, referring-expression and phrase-grounding benchmarks, and
  downstream fine-tuning.
- **RF100-VL.** Not in the paper. FT-FSOD reports MM-GDINO-L at 15.7 zero-shot and 33.6 at 10
  shots.

<a id="owl_st"></a>
### Scaling Open-Vocabulary Object Detection (OWLv2, OWL-ST)
[arXiv:2306.09683v3](https://arxiv.org/abs/2306.09683v3) · NeurIPS 2023 (2023-12) · first on arXiv 2023-06
- **Idea.** Self-training at web scale: an existing detector pseudo-labels more than 1B image-text
  pairs and OWLv2 is trained on them.
- **Experiments.** LVIS (rare-class AP from 31.2 to 44.6 with L/14) and ODinW.
- **RF100-VL.** Not in the paper. The RF100-VL paper reports OWLv2 at 13.6 zero-shot.

<a id="qwen3_vl"></a>
### Qwen3-VL Technical Report
[arXiv:2511.21631v2](https://arxiv.org/abs/2511.21631v2) · technical report, first on arXiv 2025-11
- **Idea.** A family of open vision-language models, dense 2B to 32B and MoE 30B-A3B and
  235B-A22B, with a 256K-token context, interleaved-MRoPE, DeepStack and text timestamps for
  video.
- **Experiments.** A broad multimodal suite: MMMU, math, documents, video, grounding (RefCOCO,
  ODinW-13) and counting.
- **RF100-VL.** Not in the paper. DetPO reports Qwen3-VL-30B-A3B at 11.9 on RF20-VL (class names
  and instructions).

<a id="rex_omni"></a>
### Detect Anything via Next Point Prediction (Rex-Omni)
[arXiv:2510.12798v1](https://arxiv.org/abs/2510.12798v1) · CVPR 2026 (2026-06) · first on arXiv 2025-10
- **Idea.** A 3B MLLM that detects by predicting quantised coordinate tokens. Trained by
  supervised fine-tuning on 22M examples, then GRPO with geometry-aware rewards, which reduces
  duplicates.
- **Experiments.** Zero-shot COCO and LVIS (on par with or above DINO and Grounding DINO), plus
  referring, pointing, visual prompting, GUI grounding, OCR and keypoints.
- **RF100-VL.** Not evaluated.

## Using an MLLM with a detector or segmenter

<a id="laod"></a>
### MLLM-Guided Autonomous Object Detection for Open-World Understanding (LAOD)
[arXiv:2507.10844v2](https://arxiv.org/abs/2507.10844v2) · not published, first on arXiv 2025-07
- **Idea.** An MLLM lists what to detect in each image, and an open-vocabulary detector finds
  where it is. No class list is needed at inference.
- **Experiments.** COCO-val, LVIS-minival and COCO-OOD with several MLLMs and detectors, scored
  with new metrics for localisation, naming, and both together (CAAP, SNAP, SemLoc-AP).
- **RF100-VL.** Not evaluated.

<a id="mqadet"></a>
### MQADet: A Plug-and-Play Paradigm for Enhancing Open-Vocabulary Object Detection via Multimodal Question Answering
[arXiv:2502.16486v2](https://arxiv.org/abs/2502.16486v2) · Scientific Reports 16, 6286 (2026-01) · first on arXiv 2025-02
- **Idea.** A training-free, three-stage question-answering loop in which an MLLM extracts the
  target, guides the detector and picks the best box.
- **Experiments.** RefCOCO, RefCOCO+, RefCOCOg and Ref-L4 with GPT-4o, on Grounding DINO,
  YOLO-World and OmDet-Turbo.
- **RF100-VL.** Not evaluated.

<a id="sam3_i"></a>
### SAM3-I: Segment Anything with Instructions
[arXiv:2512.04585v4](https://arxiv.org/abs/2512.04585v4) · ACL 2026 (2026-07) · first on arXiv 2025-12
- **Idea.** Extends SAM 3 so it follows full natural-language instructions (attributes,
  relations, reasoning) directly, instead of relying on an external agent that turns them into
  noun phrases. Comes with a new dataset, HMPL-Instruct.
- **Experiments.** Referring and reasoning segmentation benchmarks.
- **RF100-VL.** Not evaluated.

<a id="medsam3"></a>
### MedSAM3: Delving into Segment Anything with Medical Concepts
[arXiv:2511.19046v2](https://arxiv.org/abs/2511.19046v2) · not published, first on arXiv 2025-11
- **Idea.** SAM 3 fine-tuned on medical images with concept labels, so anatomy can be segmented
  from a text prompt, plus an agent mode where an MLLM refines the result.
- **Experiments.** X-ray, MRI, ultrasound, CT and video segmentation.
- **RF100-VL.** Not evaluated.

<a id="efficientsam3"></a>
### EfficientSAM3: Progressive Hierarchical Distillation for Video Concept Segmentation from SAM1, 2, and 3
[arXiv:2511.15833v1](https://arxiv.org/abs/2511.15833v1) · not published, first on arXiv 2025-11
- **Idea.** Distils SAM 3 into small students (RepViT, TinyViT, EfficientViT backbones) in three
  stages: encoder on SA-1B, a compact memory on SA-V, then end-to-end fine-tuning. The goal is
  generic compression, not specialisation to a domain.
- **Experiments.** Video object segmentation benchmarks.
- **RF100-VL.** Not evaluated.

## Automatic annotation and pseudo-labels

<a id="colon_bench"></a>
### Colon-Bench: An Agentic Workflow for Scalable Dense Lesion Annotation in Full-Procedure Colonoscopy Videos
[arXiv:2603.25645v3](https://arxiv.org/abs/2603.25645v3) · MICCAI 2026 (2026-09) · first on arXiv 2026-03
- **Idea.** A multi-stage agentic workflow (temporal proposals, box tracking, AI visual
  confirmation, human review) used to annotate whole colonoscopy videos.
- **Experiments.** 528 videos, 14 lesion classes and more than 300K boxes. MLLMs are evaluated
  on lesion classification, open-vocabulary video segmentation (against SAM 3) and VQA.
- **RF100-VL.** Not evaluated.

<a id="indoorcrowd"></a>
### IndoorCrowd: A Multi-Scene Dataset for Human Detection, Segmentation, and Tracking with an Automated Annotation Pipeline
[arXiv:2604.02032v1](https://arxiv.org/abs/2604.02032v1) · CVPR 2026 Workshops (2026-06) · first on arXiv 2026-04
- **Idea.** An indoor crowd dataset, used to compare foundation-model auto-annotators with human
  labels.
- **Experiments.** SAM 3, GroundingSAM and EfficientGroundingSAM on a 620-frame control subset;
  detection and tracking baselines with YOLO and RT-DETR.
- **RF100-VL.** Not evaluated.

<a id="aura"></a>
### Label Curation Using Agentic AI (AURA)
[arXiv:2602.02564v1](https://arxiv.org/abs/2602.02564v1) · not published, first on arXiv 2026-01
- **Idea.** Merges the labels of several AI annotators with Dawid–Skene EM, which estimates one
  confusion matrix per annotator; no ground truth is needed.
- **Experiments.** Classification on Food-101, CUB-200, ImageNet-ReaL and Kinetics-400: up to
  +5.8% accuracy over majority vote.
- **RF100-VL.** Not evaluated.

<a id="label_imitation_game"></a>
### The Label Imitation Game: Turing Test Network for Zero-Shot Pseudo-Label Pruning
[arXiv:2606.30875v1](https://arxiv.org/abs/2606.30875v1) · ECCV 2026 (2026-09) · first on arXiv 2026-06
- **Idea.** A learned judge (the "Turing Test Network") prunes vision-language-model pseudo-labels
  using the context of the whole dataset. A judge trained on classification transfers to
  detection pseudo-labels.
- **Experiments.** Four datasets and three VLMs, plus downstream detector training: F1 gains of
  28% on the worst categories, 44% with task-specific fine-tuning.
- **RF100-VL.** Not evaluated.

<a id="llm_fusion_layout"></a>
### LLM-Guided Probabilistic Fusion for Label-Efficient Document Layout Analysis
[arXiv:2511.08903v2](https://arxiv.org/abs/2511.08903v2) · CVPR 2026 (2026-06) · first on arXiv 2025-11
- **Idea.** Semi-supervised layout detection: regions inferred by an OCR-plus-LLM pipeline are
  fused with a teacher detector's boxes (inverse-variance weighting) to make better
  pseudo-labels.
- **Experiments.** PubLayNet with 5% of the labels: 88.2 AP (26M-parameter model), 89.7 AP with
  LayoutLMv3.
- **RF100-VL.** Not evaluated.

## Zoom and crop tools for MLLMs

<a id="deepeyes"></a>
### DeepEyes: Incentivizing "Thinking with Images" via Reinforcement Learning
[arXiv:2505.14362v3](https://arxiv.org/abs/2505.14362v3) · ICLR 2026 (2026-04) · first on arXiv 2025-05
- **Idea.** An MLLM trained end to end with reinforcement learning, with no supervised warm-up,
  to zoom into image regions with its own grounding while it reasons.
- **Experiments.** High-resolution perception (HR-Bench and others), grounding, hallucination
  (POPE) and math benchmarks.
- **RF100-VL.** Not evaluated.

<a id="lfpc"></a>
### Learning to Focus and Precise Cropping: A Reinforcement Learning Framework with Information Gaps and Grounding Loss for MLLMs (LFPC)
[arXiv:2603.27494v2](https://arxiv.org/abs/2603.27494v2) · CVPR 2026 (2026-06) · first on arXiv 2026-03
- **Idea.** Two-stage reinforcement learning that makes an MLLM actually use its crops: the
  global image is degraded so that the answer has to come from the crop, then a grounding loss
  on a few boxes sharpens the cropping.
- **Experiments.** High-resolution VQA benchmarks (HR-Bench and others).
- **RF100-VL.** Not evaluated.
