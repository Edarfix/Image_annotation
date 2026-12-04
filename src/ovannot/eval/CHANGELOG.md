# Evaluation changelog

The evaluation is frozen once the owner confirms the end of M1 (see `logs/question.txt`, Q4). From
then on, every change to `src/ovannot/eval/` gets a dated entry here, with the runs to redo.

- 2026-10-28: first version. RF100-VL protocol: pycocotools `COCOeval` on boxes,
  `maxDets = (1, 10, 500)`, one dataset at a time. Precision, recall and F1 at IoU 0.5, at the
  pipeline's `score_threshold`, greedy matching by score within each class. Sanity tests in
  `tests/test_eval.py`. Not yet frozen.
- 2026-10-28 (commit 53e3eca): task 1 metrics (`classification.py`): accuracy with a "none"
  answer and open-set recognition after Miller et al. Sanity tests in `tests/test_classification.py`.
- 2026-11-26: **frozen** by the owner (`logs/question.txt` Q4), at commit 51d3e5e; the module is
  unchanged since 53e3eca. Evidence: SAM 3 and MM-GDINO-L zero-shot reproduce the published
  RF100-VL test numbers (15.37 / 15.86 against 15.2 / 15.7) and 10-shot fine-tuned MM-GDINO-L
  gives 34.52 against 33.6 (`results/metrics/zs_sam3_all_test.json`,
  `zs_mmgdino_l_all_test.json`, `fs_ft_l_v2_all_test.json`). From now on every change here gets a
  dated entry with the runs to redo. `ovannot.rf100vl.evaluate` calls this module;
  `ovannot.rf100vl.analysis.fasteval` is a separate re-implementation (limit analyses only, checked
  against it by `analysis/validate.py`), not covered by the freeze.
- 2026-12-04: `classification.py` (task 1 metrics) deleted with task 1 (git tag
  `pre-task1-removal-2026-12-04`). `detection.py` is unchanged: no run to redo.
