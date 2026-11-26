# Distilled MM-GDINO-B student

Setting: zero-shot plus unlabelled in-domain images.

Notebook with images: [`../notebooks/06_distillation.ipynb`](../notebooks/06_distillation.ipynb).
Source: `report/REPORT_FULL.md` §3.9; `LOG.md` 2026-11-20.

**Status when this page was written: the full-test score is pending.**

- The 100 per-dataset students were training in jobs 180008/180009 (4 B200 each).
- Workstream A scores them (`ft_mmgdino_b_dist5q_t0.3`).

## 1. Setting

This is a separate setting, not plain zero-shot:

- The **train images** of each dataset are used.
- Their **labels never are**.

The aim is the accuracy of the best zero-shot pipeline at the cost of a single MM-GDINO-B
(0.126 GPU-s/image).

## 2. How it works

1. **Teacher.** `five` + Qwen3.5-122B boxes (WBF, W 1), the best full-test zero-shot pipeline
   ([`five_plus_mllm.md`](five_plus_mllm.md)), is run on the train images. Output:
   `cache/sota/fused/five_mllmq122/<dataset>/train.jsonl`.
2. **Pseudo-labels.** Teacher boxes with score ≥ τ (`scripts/sota/distill_labels.py`). Output:
   `cache/sota/distill/t5q122_<τ>/<dataset>/train.json` (COCO, with the teacher score kept).
3. **Student.** MM-GDINO-B is fine-tuned per dataset on the pseudo-labels:

   ```bash
   finetune_gdino.py --train-ann ... --select none --bs 4 --steps 900 --budget 600
   ```

   - `--select none`: there is no checkpoint selection on labels; the last weights are kept.
   - A dataset with no pseudo-box keeps the zero-shot weights.

## 3. Prompt, context, tools

- No new prompt.
- The teacher's prompts are those of its parts:
  - the name expansion ([`detectors_fusions.md`](detectors_fusions.md));
  - `mllm_detect_v1` for Qwen ([`mllm_alone.md`](mllm_alone.md)).
- The student is prompted like MM-GDINO-B: the caption of the raw class names.
- Context at inference: the image and the class names.
- No tools.

## 4. Calibration (dev = 472 valid images of the 5 dev datasets)

| τ | dev mAP |
|---:|---:|
| 0.2 | 16.97 |
| 0.25 | 18.75 |
| **0.3** | **19.73** (frozen) |

- Dev references: MM-GDINO-B before training 14.19, `eff3` 19.48, `five` 20.35.
- An earlier teacher (`five` + 122B verifier) gave 20.85 at τ 0.25.
- JSONs: `distill5q_t*_dev_valid.json`, `distill_b_t0.25_dev_valid.json`.

## 5. Eval data and results

| Set | Student mAP | Reference |
|---|---:|---|
| dev (tuning) | 19.73 | MM-GDINO-B zero-shot 14.19, `eff3` 19.48 |
| full test | **pending** (`results/distill5q_t0.3_all_test.json` or the name chosen by workstream A) | MM-GDINO-B 13.51, `eff3` 20.07, teacher 24.14 |

- **Distribution over the 100 datasets:** pending.
- On dev, the student goes from 14.19 to 19.73 (+5.5) without a single label. That is roughly the
  level of `eff3` at a third of its inference cost.

## 6. Failure modes (expected; to check on the test set)

- The student inherits the teacher's errors:
  - loose or wrong-extent boxes;
  - code-name confusions;
  - classes the teacher never finds.
- τ is shared by all datasets. Datasets where the teacher's scores are low get few or no
  pseudo-labels and stay at zero-shot.
- The notebook (§2) shows pseudo-labels next to the real train labels (shown for documentation
  only, never used). On the paper-parts image shown, the teacher boxes text lines instead of the dataset's
  page-level region.

## 7. Cost

- **Training:** ≈ 12 GPU-h for the 100 students (REPORT_FULL §6).
- **Teacher on train:** part of the Qwen 122B budget.
- **Inference:** 0.126 GPU-s/image.

## 8. Pending / to refresh

Workstream A scores the students on the full test. This page, the notebook and
`../README.md` will then be refreshed. Notes: `../../ws/A.md`.
