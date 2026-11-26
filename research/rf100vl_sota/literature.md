# Literature: RF100-VL state of the art (checked 2026-10-31)

Numbers below were read in the sources; anything not read is marked TODO(verify).

## Zero-shot, RF100-VL test (100 datasets, mAP@[.5:.95], maxDets 500)

Per-domain table of FT-FSOD (arXiv 2603.28182, Tab. 3), "0-shot / 10-shot":

| Model | Aerial | Document | Flora-Fauna | Industrial | Medical | Sports | Other | Avg |
|---|---|---|---|---|---|---|---|---|
| Detic (Swin-L) | 12.2 / 19.5 | 4.5 / 19.6 | 17.9 / 28.4 | 6.0 / 25.9 | 0.8 / 8.5 | 7.6 / 26.6 | 11.2 / 25.7 | 9.5 / 22.8 |
| SAM 3 (PE-L+) | 20.7 / 33.9 | 11.9 / 34.0 | 23.4 / 38.8 | 8.2 / 39.7 | 2.0 / 24.9 | 16.4 / 40.3 | 15.7 / 34.7 | 14.3 / 35.7 |
| MM-GDINO-L (Swin-L) | 21.5 / 32.4 | 9.2 / 30.6 | 27.9 / 41.3 | 10.3 / 37.8 | 2.1 / 18.3 | 13.3 / 33.2 | 17.5 / 32.0 | 15.7 / 33.6 |
| FT-FSOD (MM-GDINO-L) | 21.5 / 41.5 | 9.2 / 38.9 | 27.9 / 45.9 | 10.3 / 46.7 | 2.1 / 25.8 | 13.3 / 36.2 | 17.5 / 47.2 | 15.7 / **41.9** |

Other zero-shot numbers: SAM 3 paper 15.2 (14.3 in an earlier arXiv version); Gemini 2.5 Pro
11.6 (RF100-VL paper) / 13.3 (Roboflow blog); Qwen2.5-VL-72B 5.6 (RF100-VL paper).
No 2026 paper claiming a better zero-shot average was found (searches of 2026-10-31).

## Few-shot

- **FT-FSOD** (Yu et al., arXiv 2603.28182, code github.com/Intellindust-AI-Lab/FT-FSOD):
  full fine-tuning of MM-GDINO-L per dataset on the 10 shots. Two ideas:
  1. progressive fine-tuning with a plateau LR scheduler (lr 1e-4 transformer, 2e-5 backbones,
     min 1e-6, wd 0.05; 100 epochs max; patience smaller in stage 1);
  2. a "hybrid ensemble decoder" (1 stacked + 5 parallel decoder layers, re-initialised
     denoising queries).
  Checkpoints selected on the few-shot `valid` split. Needs about 96 GB GPU memory for
  MM-GDINO-L. 41.9 mAP average on RF100-VL 10-shot.
- **SAM 3 fine-tuned 10-shot**: 36.5 (SAM 3 paper), 35.7 (FT-FSOD Tab. 3).
- **DetPO** (arXiv 2603.23455, RF20-VL only): gradient-free prompt optimisation for MLLMs on
  the 10 shots, with confidence calibration. Gemini 3 Pro + DetPO 26.4 mAP on RF20-VL;
  Qwen3-VL-30B-A3B + DetPO 21.6. Finds that in-context visual examples often *hurt* MLLM
  detection compared with class names.
- **CVPR 2026 RF20-VL challenge winner** (Superb AI): 53.9 mAP on RF20-VL, with a fine-tuned
  detector, SAM 3 proposals, Qwen3-VL-32B classifying or rejecting boxes, alias search, TTA,
  WBF (see docs/reports/2026-10-28_project_review.md §6.1). Not comparable with RF100-VL.

## Fully supervised (context only)

RF-DETR (ICLR 2026, arXiv 2511.09554): 57.7 (N) to 63.2 (2XL) on RF100-VL; SAM 3 full
fine-tune 61.6. These use the full training sets, not our setting.

## Candidate models (Hugging Face, checked 2026-10-31)

| Role | Model | Status |
|---|---|---|
| OV detector | `openmmlab-community/mm_grounding_dino_large_all` (also in `shared/models/hf_local/mmgdino_large`) | local copy, provenance TODO(verify) |
| OV detector / segmenter | `facebook/sam3` | cached, runs (p00) |
| MLLM verifier / grounder | `Qwen/Qwen3-VL-30B-A3B-Instruct` | cached, runs (p01) |
| MLLM (newer) | `Qwen/Qwen3.6-35B-A3B`, `Qwen/Qwen3.6-27B`, `Qwen/Qwen3.5-122B-A10B`, `Qwen/Qwen3.5-397B-A17B` | to download; vision support TODO(verify) on model card |
| Efficient fine-tunable | RF-DETR (N–2XL), MM-GDINO-T/B | to install |

## Data facts

- Annotator instructions are **not** in the HF mirrors `probicheaux/rf100-vl-fsod` or
  `probicheaux/rf100-vl` (`dataset_metadata.json` holds names and categories only). They need a
  Roboflow export (`ROBOFLOW_API_KEY`). FT-FSOD does not use them.
- The full mirror `probicheaux/rf100-vl` reports 14,237 test images; the FSOD mirror has
  14,446. TODO(verify) which images differ and which one the paper's numbers use.

## Distilling a heavy pipeline into an efficient one (searched 2026-11-02)

- **Pseudo-label self-training, OWL-ST** (Minderer et al., NeurIPS 2023, arXiv 2306.09683):
  OWL-ViT annotates 10B web images with pseudo-boxes, weak confidence filtering, then OWLv2 is
  trained on them. LVIS rare AP rises from 31.2 to 44.6 (ViT-L/14). The student has the same
  family as the teacher; the lesson is that a filtered teacher's labels at scale beat the
  teacher.
- **Autodistill** (Roboflow, blog and open-source library): a foundation model (e.g. Grounded SAM)
  labels unlabelled images, then a small detector (YOLOv8, RF-DETR) is trained on the labels.
  This is exactly the "heavy pipeline → efficient pipeline" recipe, without a verifier.
- **Pseudo-label pruning before distillation**: "The Label Imitation Game: Turing Test Network
  for Zero-Shot Pseudo-Label Pruning" (arXiv 2606.30875, 2026). It prunes VLM pseudo-labels,
  then trains YOLO11n, and closes 38% (mAP50) and 43% (mAP50:95) of the gap to an oracle
  filter. Our MLLM verifier plays the same role as the pruner.
- **Teacher + LLM fusion for pseudo-labels**: "LLM-Guided Probabilistic Fusion for
  Label-Efficient Document Layout Analysis" (arXiv 2511.08903): teacher and LLM boxes matched by
  IoU and merged, then a light DETR is trained. Our WBF + verifier is the same pattern.
- **Model compression of SAM 3**: EfficientSAM3 (arXiv 2511.15833), progressive hierarchical
  distillation: encoder feature distillation, a compact memory, then joint fine-tuning. RepViT /
  TinyViT / EfficientViT students with a MobileCLIP text encoder; the project page reports
  models "90% smaller". It compresses the model generically; it does not specialise it to a
  target domain.
- **RF100-VL itself** includes semi-supervised baselines (YOLO + STAC: a teacher pseudo-labels
  unlabelled data for a student). Distillation on unlabelled in-domain images is therefore a
  setting of the benchmark, to be declared separately from zero-shot and few-shot (D4).

**What this means here.**
- Distil the `five + verifier` teacher into one fine-tuned MM-GDINO-B per dataset, trained on
  pseudo-labels of unlabelled in-domain images. With the FSOD `train` images only, this is a
  prototype; with the full RF100-VL train images it is the semi-supervised setting; on the test
  images themselves it is transductive (parked, needs the owner).
- Distil the verifier: a small crop classifier trained on the 122B's P(yes), to cut the
  verification cost.
