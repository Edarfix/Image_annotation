# Workstream A lab notebook (GPU-only levers), round of 2026-11-20

Append-only. Each entry: hypothesis, command, dev result, keep/drop, frozen settings, test result,
results JSON. Budget: A <= 100 GPU-h (jobs `rfvl_A_*`), `bash budget.sh`.

## 2026-11-20 start state
- GPU-h total (all ws) at start: 37.87. Queue: 180008/9 (distillation students, manager), 180129 (SAM 3
  server, manager's GPT agent: not ours).
- Dev references (valid, 5 dev datasets, 472 images; `evaluate.py --group dev --split valid`):
  `five` 20.35 (AP50 25.91), `mllm_q122` 17.07 (24.77), five:5+q122:1 (`fused/devB_five_q122`) 23.74
  (31.26), five_q122-rescored:5 + q122:1 (`fused/devB_fiveq122_q122`) 25.16 (33.19).
  Note: on dev AP50 - mAP is only 5-8 points (vs ~20 on test), so dev has less room for tightening.
- Verifier test coverage q122_five_desc 72/100 (28 left, 3,629 images, ~109k crops).

## 2026-11-20 Idea A2: finish the 122B verifier on test (robust restarts)
- Hypothesis: the 122B TP-2 engine dies stochastically after 10-25 min (RPC sample_tokens timeout), and
  progress was lost because only complete datasets were written. Per-image resume + many restarts
  finish the cache with no change of prompt/crop/model (dev-frozen rescoring unchanged).
- Code: `scripts/sota/verify.py` appends each fully-answered image to `<split>.partial.jsonl` and skips
  them on resume (dataset file written only when complete, as before).
- Command (job 180145, 2 GPUs, 4 h): `sbatch --gres=gpu:2 -c 72 --time=04:00:00 -J rfvl_A_ver122r
  --export=ALL,ATTEMPTS=30,"VLLM_EXTRA=--tensor-parallel-size 2 --disable-custom-all-reduce
  --enforce-eager --max-num-seqs 64" scripts/sota/verify.sbatch qwen3_5_122b --pred $C/fused/five
  --split test --datasets @research/rf100vl_sota/lists/rem_q122_five_desc_A.txt (smallest first)
  --topk 30 --names-file research/rf100vl_sota/name_expansions/mistral-large-4.json
  --out $C/verify/q122_five_desc --concurrency 32`

## 2026-11-20 Idea A1: SAM 3 box tightening
- Hypothesis: MLLM and fused boxes are loose (AP50 - mAP ~ 20 on test); a SAM 3 box prompt gives the
  object's mask, whose extent is a tighter box. Gate by IoU(old, new) / SAM IoU to avoid replacing a
  right-convention box by a part/whole mismatch.
- Code: `scripts/sota/tighten.py` (GPU, Sam3TrackerModel from the facebook/sam3 checkpoint, single-mask
  box prompts, top-K boxes per image, caches mask box + predicted IoU + object logit),
  `scripts/sota/tighten.sbatch`, `scripts/sota/tighten_apply.py` (CPU policy + dev sweep).

## 2026-11-21 A1 dev results (job 180150 tight caches, top-150 boxes/image, 0.06-0.13 GPU-s/image)
- Probe 180147: mask box from my direct upsampling == processor `post_process_masks` box (exact, 3 images).
- Sweep (`tighten_apply.py --sweep`, results/A/sweep_dev_*.json; logs/A/sweep_dev_*.log). Box-only
  (beta 0): gates are nearly inactive (SAM box prompts keep the mask inside/near the box, IoU(old,new)
  >= 0.7 almost always). Best box-only: q122 +0.73 (lam 1), ML4 +0.70, Sonnet +0.16, Opus +0.13, five
  +0.12, five+q122 +0.05, five_q122+q122 +0.08 -> box-only alone is small on dev (dev AP50-mAP is small).
- **SAM predicted IoU as a confidence** (score *= iou^beta) is the real gain:
  | source (dev) | base | lam0 b1 | lam .5 b1 | lam .75 b1 | lam 1 b1 |
  |---|---:|---:|---:|---:|---:|
  | mllm_q122 (472 img) | 17.07 | 19.28 | **19.94** | 19.96 | 20.05 |
  | Mistral L4 (dev50) | 15.27 | 16.02 | **16.43** | 16.49 | 16.45 |
  | Sonnet (dev50 cal) | 34.42 | 36.90 | **36.94** | 37.04 | 36.43 |
  | Opus (dev50 cal) | 36.06 | 38.13 | **38.37** | 38.18 | 38.13 |
  Fusions (lam .5): beta 2 / 3 / 4 / 6: five 20.67 / 20.26 / 20.02 / 19.61 (base 20.35); five+q122
  24.33 / 24.30 / 24.27 / 23.40 (23.74); five_q122+q122 **25.61** / 25.46 / 25.02 / 24.75 (25.16).
  Pre-fusion instead (q122 tightened lam .5 b1, then WBF IoU .7): five:5+q122tb:1 24.18 (w2 23.98);
  five_q122:5+q122tb:1 25.55 (w2 24.39).
- **Frozen** (rule of Q-A20: > +0.3 on dev): T-mllm = lam 0.5, beta 1, no gates, on MLLM-alone boxes
  (mean dev gain +2.2 over 4 MLLMs); T-fus = lam 0.5, beta 2, no gates, on the top-150 boxes of a fused
  output (+0.32 / +0.59 / +0.45). Gates dropped (inactive).
- Test jobs: 180515 (mt5/mt10 MLLM + B fusions), 180516 (mllm_q122, five_mllmq122 full test), 180517
  (five full test); 180514 dev tight of the pre-fusion variant (to test pre+post combined).

## 2026-11-21 A1 test results (frozen T-mllm lam .5 beta 1; T-fus lam .5 beta 2; script ws/A_tight_test.sh)
- Pre+post combo on dev (q122 T-mllm before fusion, then T-fus on the fused output): 25.76 vs post-only
  25.61 -> not kept (noise, extra GPU pass).
- Results JSON: results/A/A_{base,tight}_<name>[_mt5]_all_test.json. Tight caches cache/sota/tight/<tag>/,
  outputs cache/sota/A/test_<name>/.
  | input | eval | base | tightened | delta |
  |---|---|---:|---:|---:|
  | Qwen3.5-122B alone (T-mllm) | full test | 15.13 | **16.94** | +1.81 |
  | Qwen3.5-122B alone | mt5 | 22.16 | 23.93 | +1.77 |
  | Sonnet alone | mt5 | 29.73 | 30.14 | +0.41 |
  | Opus alone (95 ds) | mt5 | 30.25 | 30.86 | +0.61 |
  | GPT-5.6 alone | mt5 | 20.71 | **24.52** | +3.81 |
  | GLM 5.3f alone | mt5 | 17.32 | 20.35 | +3.03 |
  | Mistral L4 alone | mt5 | 22.33 | 24.70 | +2.37 |
  | Qwen3-VL-30B alone | mt5 | 19.22 | 21.22 | +2.00 |
  | `five` (T-fus) | full test | 21.56 | 21.46 | -0.10 |
  | `five`+q122 (T-fus) | full test | 24.14 | 24.17 | +0.03 |
  | `five` / five+q122 | mt5 | 27.91 / 31.68 | 27.86 / 31.67 | ~0 |
  | five+Sonnet w5 / +Opus w5 / +GPT / +GLM / +ML4 / +Q3VL / +q122 | mt5 | 35.88/35.42/31.41/30.74/33.88/29.66/31.68 | 35.95/35.79/31.58/30.75/33.04/29.81/31.67 | -0.8..+0.4 |
- Verdict: KEEP T-mllm for MLLM-alone pipelines (+1.8 full test, +0.4..+3.8 mt5, larger for the weaker
  rankers: SAM's predicted IoU mostly fixes their ranking; AP50 also rises). DROP T-fus: the dev gain
  (+0.3..+0.6) does not transfer (full test -0.1/+0.03; AP50 falls 0.7, i.e. GT boxes are not mask-tight).
- Cost: tighten 0.06-0.13 GPU-s/image incl. image encoder (logs/sota/rfvl_A_tight_*.log).

## 2026-11-21 A2: 122B verifier finished on test (100/100) and scored
- 180145 (4 h, 15 restarts) verified 26 of 28 datasets; 180510 (2 GPUs, 41 min) finished liver-disease (resumed
  from 353/398 images thanks to the per-image partial file) and fruitjes. Engine deaths continued (RPC
  sample_tokens timeout every 10-25 min); per-image resume + many attempts was enough.
- Cost (efficiency.py, all q122 test verify jobs): active 0.744 GPU-s/image (busy engine time), all-in 7.48
  GPU-s/image (restarts, failed attempts and idle included).
- `VERIFIER=q122 scripts/sota/zs_top.sh test all score` (dev-frozen alpha .25, p_rest .05):
  **zs_top_q122 23.20** (AP50 37.57; mt5 29.68) vs five 21.56 (+1.64; dev was +4.0).
- 25.16-dev recipe (five_q122:5 + mllm_q122:1, IoU .7): **25.08** full test (AP50 40.85; mt5 32.46) vs
  five+q122 24.14 (+0.94). results/zs_top_q122_all_test.json, results/zs_top_q122_mllm_q122_all_test.json.
- Verifier on the new 4-way best (B's five:5+q122:1+ML4v2:1+GLMv2:1): replace five by five_q122 before WBF.
  Dev 25.46 -> 26.22; full test 27.35 -> **27.68** (AP50 46.21; mt5 35.05 -> 35.23).
  results/zs_top_q122_4way_all_test.json (cache/sota/A/top_q122_4way).

## 2026-11-21 A3: distilled student (manager's 180008/9 + my resubmits 180506-9)
- 180008/9 completed only 57/100 datasets: two of the 4 per-GPU processes per job died (CUDA OOM: all four
  processes ended on the same GPU; one cuDNN error). Resubmitted the 43 missing datasets as four 1-GPU jobs
  (`SOTA_SHARD=i/4`, same args, finetune_gdino.py skips finished datasets): all completed.
- **zs_distill5q_t0.3 = 16.81** full test (AP50 27.50; mt5 23.60) vs MM-GDINO-B 13.51 (same arch, +3.30)
  at 0.126 GPU-s/image (best mAP per GPU-s after SAM 3: 133.9 vs 151.8). Below sam3_mx (18.70, 0.152).
  results/zs_distill5q_t0.3_all_test.json. Setting: zero-shot + unlabelled train images (semi-supervised).

## 2026-11-21 Efficiency (results/efficiency.json, efficiency.png)
- `python scripts/sota/efficiency.py --vllm mllm_q122=178731,178732 --vllm mllm_q9=178733 --vllm
  ver_q122=162735,162736,162737,162738,178753,179739,179897,179898,180145,180510 --plot results/efficiency.png`
- New points: distill_student 0.126 / 16.81; mllm_q122_tight 0.522 / 16.94; five_ver122 1.584 / 23.20;
  five_ver122_mllm122 2.025 / 25.08. tight_sam3 component 0.082 GPU-s/image (full-test inputs, top-150).
