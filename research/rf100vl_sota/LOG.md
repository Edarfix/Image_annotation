# Log (newest last)

## 2026-10-31

- **Literature check** → literature.md. Bar: zero-shot 15.7 (MM-GDINO-L), 10-shot 41.9 (FT-FSOD).
- **Infrastructure.**
  - `scripts/sota/propose.py` (in the vLLM container) caches raw proposals per model/dataset/split
    under `cache/sota/proposals/<model>/<dataset>/<split>.jsonl`.
  - `scripts/sota/propose.sbatch` runs one shard of datasets per GPU.
  - `scripts/sota/evaluate.py` (CPU, `source research/rf100vl_sota/env.sh` first) scores them with
    `ovannot.eval.detection.coco_map`.
  - Login node has no uv: an x86 uv lives in `$WORKING_DIR/.uv-x86`, with venv `.venv-x86`.
  - /tmp is not shared with compute nodes: job files go under `scripts/sota/`.
- **SAM 3 batched**: vision features computed once per image and expanded over 16 prompts, in bf16.
  0.12–0.18 s/img on dev (the old HTTP server took up to 45 s/img under load). Dev valid mAP
  **16.22** (p00 run: 16.4; the difference comes from bf16 and the 0.01 threshold).
- **MM-GDINO-L is broken in transformers 5.13** (shared hf_local copy *and* official
  `openmmlab-community/mm_grounding_dino_large_all`). Dev mAP is 0.34, with boxes visibly shifted
  on a raccoon image. On the same image, IDEA GDINO-tiny is accurate and MM-GDINO-B is close.
  The cause (HF port, or a library bug in the Swin-L path) is not investigated yet.
- The SAM 3 repo ships an RF100-VL fine-tuning recipe:
  `sam3/train/configs/roboflow_v100/roboflow_v100_full_ft_100_images.yaml`, with 20 epochs ×
  1,500 samples, lr scale 0.1 and 1008 px. That is about 3 GPU-h per dataset: too much for
  100 datasets as written.
- **transformers 5.13 GDINO regression confirmed.** With 4.57.6 (overlay venv
  `.envs/Image_annotation__arm-container-tf457`, `--system-site-packages` on the container python), MM-GDINO-L boxes are right.
  Dev: MM-GDINO-L 14.72, MM-GDINO-B 14.19, GDINO-B 10.61, GDINO-T ≈8. Run every GDINO model with
  `SOTA_PY=/lustre/work/pdl16831/udlf0da1f/.envs/Image_annotation__arm-container-tf457/bin/python`.
- **SAM 3 on the full test**: 15.41 mAP on 94 datasets (published 15.2). This validates our
  evaluation against a published number (Q4). Six datasets ran out of memory in mask upsampling;
  `propose.py` now post-processes boxes only, and they are being re-run.
- **Fusion (fuse.py, WBF) on dev**:
  - SAM 3 + MM-GDINO-L: IoU 0.55 → 17.19, IoU 0.7 → 17.87, IoU 0.8 → 17.78; union 16.60.
  - Weights 2:1 → 17.36, 1:2 → 17.74.
  - Three sources (+ MM-GDINO-B) → **18.47**; SAM 3 + MM-GDINO-B → 17.61.
- **Name expansion** (`expand_names.py`, Mistral Large 4, class names only) on dev: about 38k
  tokens, mostly reasoning. Phrases are sensible on 4 datasets; ufba-425's FDI tooth numbers are
  read as traffic signs (names-only zero-shot cannot fix that).
- The Mistral API needs `top_p=1` when temperature is 0. Python urllib hangs behind the proxy, so
  the script uses curl.
- Cluster busy: fair-share priority, no hard per-user cap. `scontrol top` is denied;
  `scontrol hold/release` on our own jobs works for ordering.
- **Full-test reproductions (100 datasets)**: SAM 3 **15.37** (published 15.2), MM-GDINO-L
  **15.86** (published 15.7), MM-GDINO-B 13.51. Evaluation and proposal caches validated (Q4).
- **Verifier** (`verify.py` + `rescore.py`, Qwen3.6-35B-A3B, crop with red box, P(yes) from
  logprobs, top-30 boxes/img) on `three`: 18.47 → **20.57**. Flat for α in 0.25–0.75; α = 1
  (verifier only) is worse (17.9). About 60 verifications/s on one B200 (dev: 14k calls in about 4 min).
- Name expansion done for all 100 datasets (100 calls, 23.5k in / 352k out tokens, ≈ $1.5 at
  list price).
- Session interrupted at about 16:00 and resumed at 18:00; the few-shot sub-agent was resumed.
- **Fusion `five` + descriptions in the verifier prompt** (Mistral-expanded alt names as "(desc)"):
  `five` 20.35 → crop prompt 23.07 → desc prompt **23.78** (α 0.25, p_rest 0.05; Qwen3.6-35B-A3B).
  Frozen in `scripts/sota/zs_top.sh` (IoU 0.7, α 0.25, p_rest 0.05).
- Qwen3.5-9B / 122B dev verifier jobs (162191/162192) died: vLLM's torch.compile cache in $HOME
  hit the quota. `serving/launch_vllm.sh` now sets `VLLM_CACHE_ROOT` and `TRITON_CACHE_DIR` under
  `$WORKING_DIR/Image_annotation/.cache/vllm`. Resubmitted as desc variants (162207/162208).
- **Test, zero-shot `five` (no verifier): 21.56 mAP** (held-out 95: 21.66; published SOTA 15.7). Test verification with Qwen3.6-35B desc launched (162210–162213).

## 2026-10-31: few-shot fine-tuning of MM-GDINO (dev)

- **Built** `scripts/sota/finetune_gdino.py` + `finetune_gdino.sbatch` (MODEL DATASETS [args], `SOTA_SHARD=i/n`).
  Per dataset: fine-tune on `train` (10-shot) with caption "a. b. c." (verified in transformers 4.57:
  `build_label_maps` groups tokens between delimiters 101/102/1012/1029, so class i = i-th phrase;
  class names are sanitised of "." and "?"). HF's `GroundingDinoImageLoss` offsets labels wrongly for
  batches of 3+ images (uses len(label_maps[i]) instead of a cumulative offset): monkeypatched.
  Recipe: AdamW lr 1e-4 (transformer/heads), 2e-5 (image+text backbones), wd 0.05, grad clip 0.1,
  warmup 20, bf16 autocast, aux loss on, multi-scale short side 480-800 (max 1333) + hflip.
  Selection: valid even coco ids (cap 80 imgs) every 100 steps, zero-shot (step 0) is a candidate,
  lr x0.5 on a non-improving eval, stop after 5, best weights kept in CPU RAM (no checkpoint on disk).
  Inference = `MMGDinoProposer` (bf16 autocast, thr 0.01, 500/img) -> `cache/sota/proposals/ft_<model>_<tag>/`.
  `evaluate.py` got `--parity odd|even|all` (held-out half = odd ids).
- **Dev valid mAP** (odd half = held-out; full valid in brackets). Zero-shot B 18.19 [14.19], L 16.75 [14.72].
  - B v1 (bs4, 400 steps, <=420 s, eval/50, decay 0.3): 33.33 [29.23]
  - B v2 (bs4, <=900 steps, 600 s, eval/100, decay 0.5): **38.88 [36.45]**
  - L v2 (bs2 x accum2, 720 s): **37.67 [35.84]**
  - Per dataset v2 odd [full], ufba/apoce/frc/vale/paper-parts: B 5.7[4.6] 52.7[48.3] 50.5[45.3] 65.3[60.3] 20.1[23.7];
    L 4.6[4.2] 47.7[47.7] 49.4[44.7] 61.1[55.3] 25.5[27.4].
  - v1->v2 change: longer training (v1 stopped too early with lr decay x0.3 on noisy selection mAP).
- **Time**: B ~10-11 min/dataset (600 s train + valid/test inference 20-80 s), L ~13 min (720 s train, 1.35 s/step).
  GPU use for this work ~5.8 GPU-h (gpu_hours.sh difference, includes failed/aborted runs).
- **Problems**: L v1 OOM at 178 GB on a batch of 4 large images (pure-PyTorch deformable attention): use
  `--bs 2 --accum 2` for L plus `expandable_segments`. ufba-425 (numeric tooth ids as class names) stays ~5 mAP.
  An early suspicion that L was broken was wrong (it was ufba being hard); L ~ B after fine-tuning.
- 100-dataset estimate (v2 recipe): B ~18 GPU-h, L ~23 GPU-h. Not launched.
- **Few-shot sub-agent report** (details in its own entries above): MM-GDINO fine-tuned per dataset
  (v2 recipe, `finetune_gdino.py`). Dev odd half: B 38.88, L 37.67 (zero-shot 18.2 / 16.8).
  ≈5.8 GPU-h. Launched on all 100 datasets: B 162214–162223, L 162224–162233 (≈41 GPU-h est.).
- **Few-shot fusion, dev odd half** (WBF): ft-B + ft-L IoU 0.6 → 42.82, IoU 0.7 → **43.04**;
  + zero-shot `five` (weights 2:2:1) → **43.53**. Verifier on top being tested (162234).
- Verifier size on dev (five, desc, α .25 p_rest .05): 9B 23.66, 35B 23.78, 122B **24.35** → efficient = 9B, top = 122B. 122B test verify 162236–9. Efficient fusion `eff3` (SAM 3 + sam3_mx_self + MM-GDINO-B): dev 19.48, **test 20.07** (no verifier); 9B verify dev 162243, test 162244+.
- **Bug: co-located verify jobs shared port 8000.** vLLM binds with SO_REUSEPORT, so two jobs on
  one node split requests between their servers. Same model: harmless (q36 test shards 162211/2).
  Different model: 404 → neutral 0.5 (dev job 162243, 9B, cancelled; 162234 timed out).
  `verify.sbatch` now uses port 20000 + jobid % 20000. Audit: all earlier dev verify logs have
  0 failed calls; q36 test shards have 96 timed-out calls each (one concurrency burst, ≈0.1%,
  scored 0.5). Pending jobs were resubmitted: dev 162249/162250, 9B test 162251–4,
  122B test 162255–8.
- **Test verify too slow (client-bound).** The q36 test shards (162210–3) timed out at 1.5 h after
  5 datasets: `verify.py` decoded and cropped every image of a dataset serially in the event loop
  before requests flowed, so the GPU idled (vLLM metrics show it idle; 192 timeouts per shard).
  Fix: ≤ concurrency/8 images in flight, decode/crop in a 24-thread pool. The q36 test outputs were
  deleted. q36 is no longer run on test (dev picked 9B = efficient, 122B = top); the 9B test jobs
  run at 3 h, the 122B ones at 4 h.
- **Dev results (verifier runs with 0 failed calls):**
  - Efficient zero-shot: `eff3` + 9B verify (α .25, p_rest .05) → **22.68** (19.48 without).
  - Few-shot top (dev odd half): `fs_bl_five` + q36 verify → **44.79** at α .25 (43.53 without;
    α .5 → 41.9, α 1 → 31.4: the fine-tuned detector should dominate).
  - Few-shot efficient: ft-B alone 38.88; WBF ft-B:eff3 2:1 → 40.36, 4:1 → **40.67**.
- **Few-shot verifier with 2 train exemplars/class** (`--exemplars 2`, q36, dev odd): best 45.00 (α .5) vs 44.79 without (α .25) → +0.2, within noise, 3× image tokens. Not adopted; flatter in α (α .5 no longer hurts).
- 2026-11-01: owner added a deliverable: report notebook (task, results, explanations). Built by `scripts/sota/make_report.py` (Q13). Dev result JSONs written for the verifier variants (zs_top_q9/q36/q122, zs_eff_q9, fs_top).

## 2026-11-02: test numbers that were computed but never scored; the 122B verifier bug

- **Scored on test (CPU, caches from 2026-11-01)** (`scripts/sota/tmp/eval_pending.sh`):
  - few-shot ft-L v2 alone **34.52** (held-out 34.33); ft-B v2 alone 33.76;
  - WBF ft-B + ft-L (IoU 0.7) **39.38**; + zero-shot `five` (2:2:1) **40.97** (held-out 40.73;
    published FT-FSOD 41.9);
  - few-shot efficient, WBF ft-B : eff3 = 4:1, **37.49**.
- **Bug: the 122B test verification was mostly void.** 364,568 of 433,380 boxes (84%) had
  P(yes) exactly 0.5. In all four jobs (162255–8) the vLLM engine (tensor parallel 2) died about
  15 min in ("TimeoutError: RPC call to sample_tokens timed out", EngineDeadError). Every later
  request got "Connection error", and `verify.py` turned each failure into a silent neutral 0.5.
  So "zs_top_q122 test 21.71" measured almost nothing (deleted). Dev verify caches are clean
  (≤ 2.3% exact 0.5, the legitimate "neither yes nor no in the top-10" case), so the dev numbers
  stand.
  - Fix: `ask()` returns None on failure; a dataset with any failed call is not written;
    `verify.py` checks the server before each dataset and exits non-zero; `verify.sbatch`
    restarts vLLM and resumes, up to 4 times.
  - 83 corrupt q122 test files deleted (17 valid kept).
- Resubmitted: 122B `five` test (162649–52, 4 × 2 GPUs), 9B `eff3` test (162653–60), 35B
  few-shot top `fs_bl_five` test (162661–8).
- **Distillation prototype started** (dev): teacher proposals on the `train` images of the 5
  dev datasets (labels unused; 162669–73), then `distill_labels.py` → pseudo-COCO →
  `finetune_gdino.py --train-ann --select none` (label-free).
- **Anthropic sub-agent benchmark** (first one): 90 dev crops (40 true / 50 false candidate
  boxes, `claude_sample.py`), same crops and questions as the Qwen verifier; Opus 5.5 and
  Haiku 5.5 sub-agents answer yes/no + P(yes); truth kept apart.
- Noted while building it: the Mistral expansion of ufba-425's class "26" (an FDI tooth number)
  is "red circle with right arrow; no right turn sign". Expansions of code-like names can
  mislead the detectors and the verifier.
- **Verifier benchmark, 90 dev crops** (`claude_score.py`, scores in `claude_bench/scores.json`):
  Qwen3.5-122B acc 0.800 / AUC 0.878; Claude Opus 5.5 (sub-agent) acc 0.856 / AUC 0.917;
  Claude Haiku 5.5 acc 0.778 / AUC 0.833. Opus's lead over the 122B is within noise at n = 90
  (about ±0.04). Cost: Opus about 106k tokens, Haiku about 126k, for 90 crops (about 1.2–1.4k per crop), so it would be
  about 500M tokens for the test top-30 boxes: benchmark only, not a pipeline component.
- **Distillation prototype, dev valid (label-free student).** Teacher = `five` + Qwen3.5-122B
  verifier (dev 24.35), run on the 5 dev datasets' FSOD `train` images (labels unused; teacher
  mAP there 20.99). Pseudo-labels = teacher boxes with final score ≥ τ (`distill_labels.py`).
  Student = MM-GDINO-B fine-tuned on them, 900 steps / 600 s, no checkpoint selection
  (`--select none`). Where the teacher kept no box (ufba-425), the student keeps its zero-shot
  weights.
  - τ 0.25 (≈1,150 boxes): **20.85** dev mAP, vs 14.19 for its zero-shot init, 19.48 for `eff3`
    (3 detectors fused) and 22.68 for eff3 + 9B verifier. One small model at ≈0.1 s per image
    recovers 66% of the gap between MM-GDINO-B and the 5-detector + 122B teacher.
  - τ 0.35 (≈470 boxes): 15.44, too few pseudo-boxes.
  - Per dataset (τ 0.25 vs teacher): apoce 29.4 vs 32.4, frc 8.9 vs 13.4, vale 63.5 vs 66.2,
    paper-parts 2.5 vs 9.8 (the verifier's gain on documents does not transfer), ufba 0 vs 0.
  - Setting: zero-shot plus unlabelled in-domain images (RF100-VL's semi-supervised family),
    to be declared separately (D4). τ chosen among 2 values on dev (global setting, D3).
  - Next: more unlabelled images (the full RF100-VL train splits, not downloaded); soft labels
    (teacher scores) instead of a hard threshold; test run on the 100 datasets.
- **Mistral API models on the same 90 crops** (`api_bench.py`; key read from `~/.vibe/.env`, never
  printed). The key serves `mistral-large-4` (vision) and `zai-glm-5-3` (text only) or
  `zai-glm-5-3-flash` (vision). Neither gives usable logprobs (Large 4 refuses them; GLM flash
  reasons first), so both answer JSON yes/no + p_yes. Greedy requests need top_p = 1, and the
  free plan rate-limits more than 2 parallel requests.
  - GLM 5.3 flash: acc 0.811 / AUC 0.860; Mistral Large 4: acc 0.756 / AUC 0.829
    (Qwen3.5-122B 0.800 / 0.878, Claude Opus 5.5 0.856 / 0.917, Claude Haiku 5.5 0.778 / 0.833).
  - Tokens: Large 4 57k in / 26k out; GLM flash 53k in / 22k out (≈ $0.3 at list price).
  - Reading: no API model beats the local 122B as a verifier. Verbal probabilities rank boxes
    worse than logprobs (AUC), and the test would need about 430k calls. API models stay for
    text tasks (name expansion).

## 2026-11-02 evening / 2026-11-03: tests A (name expansion LLMs), B (MLLM alone), C (agent loop)

All on dev `valid` (5 datasets) unless stated; owner asked for the three on 2026-11-02.
- **A. Name expansion by other LLMs** (`expand_names.py`, same prompt; GLM 5.3 `zai-glm-5-3` via
  the Mistral API on all 100 datasets, 21k in / 176k out tokens; Claude Opus 5.5 sub-agent on all
  100 with opaque dataset ids, ≈78k tokens → `name_expansions/{zai-glm-5-3,claude-opus-5.5}.json`).
  `expand_names.py` now calls the API with httpx: with curl the key was on the command line.
  - SAM 3 self-WBF: Mistral 17.87, GLM 17.97, Claude **19.38**. MM-GDINO-L self-WBF: Mistral
    13.15, GLM 10.74, Claude 14.72.
  - In `five` (same recipe, names swapped): Mistral **20.35**, Claude 19.96, GLM 19.70; all
    three name sources together (9 sources) 20.21. Reading: the better single-model names do
    not carry over to the fusion; keep Mistral's in `five`. GLM fixes ufba-425's tooth numbers
    (Mistral read "26" as a road sign) but ufba-425 stays ≈0.
- **B. MLLM-alone detection** (`mllm_detect.py` / `.sbatch`: one call per image, class names
  only, JSON boxes + a verbal confidence; `mllm_bench.py` scores everyone on the same images).
  - Coordinate conventions checked on 10 images × 2 datasets (raw answers saved, re-read offline
    with `--reparse-from`): Mistral Large 4 always answers relative 0–1000 xyxy (`box_2d`, often a
    single object instead of a list), whatever the prompt asks; GLM 5.3 flash follows the prompt
    and is better in pixels (33.7 / 52.5 vs 31.1 / 19.5). Qwen: native relative 0–1000.
  - dev50 (first 50 valid images of each dev dataset): Qwen3.5-122B 18.78, Qwen3.5-9B 17.88,
    GLM 5.3 flash 17.87, Qwen3-VL-30B 17.12, Qwen3.6-35B 16.86, Mistral Large 4 15.27; SAM 3 16.05
    and MM-GDINO-L 14.94 on the same images. Full dev: 122B 17.07, 9B 16.90, 35B 16.34,
    Qwen3-VL-30B 15.98 (SAM 3 16.22). No failed call; truncated answers: GLM flash 54/250,
    Qwen3-VL-30B 28/472.
  - apoce50 (60 objects): Claude Sonnet 5.5 37.42, Claude Opus 5.5 35.89 (sub-agents, pixel boxes
    on images resized to 1280 px, no pixel-analysis code: checked), vs SAM 3 20.90, Qwen3-VL-30B
    27.53. Large lead, small sample.
  - **MLLM boxes as a fusion source** (new): WBF `five`:5 + `mllm_q122`:1 at IoU 0.7 = **23.74**
    (vs 20.35; weights 1:1 22.92, 2:1 23.21); with the 9B 22.87. After the 122B verifier:
    `five_q122`:5 + `mllm_q122`:1 = **25.16** (vs 24.35). The MLLM is strongest where the
    detectors fail (paper-parts 7.3 vs 3.9). 3 weight settings tried on dev: confirm on test.
- **C. Agent + SAM 3 prompt loop** (few-shot; `sam3_prompt_server.py`, `agent_sam3.py`,
  `agent_sam3/NOTES.md`, `agent_sam3/CLAUDE_TASK.md`): code written by a sub-agent, not run. The
  server job 162870 waited in the queue, then hit the 1:30 limit the main thread had set to get
  it backfilled; the sub-agent ended with the session.
- **Test verifier runs** (162735–54): 14 jobs hit their 3 h limit, 2 failed (122B engine
  deaths again). Coverage: q122_five 60/100, q9_eff3 47/100, q36_fs_bl_five 25/100. Caches
  resume; ≈45 GPU-h spent. GPU-hours 116.4 / 200 on 2026-11-03.
- GPU jobs for A and B took 3–9 min each once started (sam3/mmgdino_l × glm/claude names on dev
  valid; 4 Qwen MLLM-alone runs). Pending verify jobs had been given `nice=300` so that these
  short jobs start first.

## 2026-11-19 (workstream A): MLLM-alone test runs, verifier cache completion, hang fix

- **Root cause guess for the Qwen3.5 test failures** (HANDOFF §4.1): every long verify job ran
  with `--enable-prefix-caching`; the 9B jobs did not die but *hung* (vLLM log: `Running: 9 reqs`,
  0 tok/s, /health OK, so no restart: 7 jobs × 3 h lost on 2026-11-02); the 122B ones died with an
  RPC timeout. The dev MLLM-alone jobs (prefix caching off, the default for this hybrid model)
  ran clean. Changes: `verify.sbatch` now runs without prefix caching (`PREFIX_CACHE=1` restores
  it), both wrappers start `scripts/sota/vllm_watchdog.sh` (kills a server whose engine shows 3 min
  of zero throughput with running requests, so the restart loop resumes), the 122B runs add
  `--disable-custom-all-reduce`. `mllm_detect.py` no longer writes a dataset with failed calls
  (`.failed.json`, exit 1; exit 3 at once when /health fails) and `mllm_detect.sbatch` restarts
  and resumes (4 attempts); `--dataset-workers` overlaps small datasets.
- **Submitted** MLLM-alone boxes on the full test (same prompt / settings as dev):
  Qwen3.5-122B (`mllm_q122`, 2 jobs × 50 datasets, TP 2, 178731/178732), Qwen3.5-9B (`mllm_q9`,
  178733). Dev timing: 122B 0.66 GPU-s/image, 9B 0.24 → ≈5.3 + 1.0 GPU-h + startups.
- **Verifier cache completion estimate** (written before submitting). Remaining crops (top-30 per
  image of the fused input): q122_five_desc 40 datasets, 6,153 images, 184,590 crops;
  q9_eff3_desc 53 datasets, 8,158 images, 244,740 crops. Rates from the finished 2026-11-02 jobs
  (wall time incl. server starts): 122B job 162736 93,450 crops in 49 min on 2 GPUs →
  0.063 GPU-s/crop → **≈3.5 GPU-h**; 9B job 162739 38,670 crops in 10.7 min on 1 GPU →
  0.017 GPU-s/crop → **≈1.3 GPU-h** (+ startups, say 6 GPU-h total, cap 9). Fits the 110 GPU-h share:
  submitting both (same commands as 2026-11-02, they resume). q36 few-shot cache: not in A's scope.

## 2026-11-19 (workstream A): dev calibration of `eff3` + 9B MLLM boxes; distillation test plan

- `eff3` + `mllm_q9` (WBF IoU 0.7), weight eff3:mllm on dev: 1:1 21.53, 2:1 22.01, **5:1 22.18**
  (eff3 alone 19.48) → frozen 5:1 (`results/A_eff3_plus_q9_w5_dev_valid.json`). After the 9B
  verifier, `eff3_q9`:5 + `mllm_q9`:1 = 22.54 < `eff3_q9` 22.68: not carried to test.
- `fuse.py`: all-zero-score WBF cluster gave a NaN box (1 ufba-425 dev image); now a plain mean.
- **Plan, distilled MM-GDINO-B student on the 100 test datasets** (HANDOFF §5; question.txt Q-A1):
  same recipe as dev 20.85. (1) teacher = `five` + 122B verifier (α .25, p_rest .05) on the FSOD
  `train` images of the 95 non-dev datasets (dev 5 already done; labels never read): 5 detector
  proposal jobs (3,829 images × 0.84 GPU-s ≈ 1 GPU-h + loads → ≈1.7 GPU-h), fuse, 122B verify top-30
  (≈3,829 × 27 crops × 0.063 GPU-s ≈ 1.8 GPU-h + start → ≈2.5 GPU-h); (2) `distill_labels.py`
  τ 0.25; (3) `finetune_gdino.sbatch mmgdino_b --train-ann ... --select none --bs 4 --steps 900
  --budget 600 --splits test` (dev: 5 datasets in 33 min on 1 GPU → ≈11–12 GPU-h for 100).
  **Estimate ≈ 16 GPU-h (cap 25).** Student inference = MM-GDINO-B cost (0.126 GPU-s/image).

- 2026-11-19 (C) Agent harness built (agent_tools/agent_mcp/agent_run/agent_openloop, card to come):
  stdio MCP tools detect/zoom/show_boxes/submit over a SAM 3 HTTP server; plumbing checked with a mock
  detector for `claude -p` (only mcp__det__* offered/called) and `codex exec` (MCP calls need
  `mcp_servers.det.default_tools_approval_mode="approve"`; code_mode_host must stay enabled).
  Refs on mt2: SAM 3 23.51, five 31.30. GPU jobs 178736 (SAM 3) / 178757 (SAM 3 + Qwen3.6-35B) queued.

## 2026-11-19 (workstream A): existing full-test pipelines scored on the mini-tests; costs

- Every existing full-test prediction set scored on mt10 / mt5 / mt2 (`evaluate.py --images
  lists/mtN_test.json`; results `results/<name>_mtN_all_test.json`). `zs_sam3_mx`
  (`fused/sam3_mx_self`: SAM 3 with Mistral-expanded names, self-WBF) scored on the full test for
  the first time: **18.70**.

  | name | full test | mt10 | mt5 | mt2 |
  |---|---:|---:|---:|---:|
  | zs_sam3 | 15.37 | 18.75 | 20.19 | 23.51 |
  | zs_mmgdino_l | 15.86 | 19.25 | 22.82 | 25.99 |
  | zs_mmgdino_b | 13.51 | 16.47 | 19.31 | 23.21 |
  | zs_sam3_mx | 18.70 | 22.40 | 24.56 | 28.51 |
  | zs_eff3 | 20.07 | 23.65 | 26.62 | 29.88 |
  | zs_five | 21.56 | 25.27 | 27.91 | 31.30 |
  | fs_ft_b_v2 | 33.76 | 39.32 | 42.18 | 44.22 |
  | fs_ft_l_v2 | 34.52 | 40.34 | 42.69 | 46.44 |
  | fs_bl_0.7 | 39.38 | 45.39 | 47.34 | 49.76 |
  | fs_bl_five | 40.97 | 46.82 | 48.94 | 50.90 |
  | fs_b_eff3_4 | 37.49 | 42.97 | 45.55 | 48.16 |

  Rankings agree across the four sets (mini-tests higher, as expected). `fs_*` are few-shot.
- Detector costs from the 2026-10-31 `propose.py` logs (`scripts/sota/efficiency.py`, B200, batch
  1, inference only): SAM 3 0.101, SAM 3 mx 0.152, MM-GDINO-B 0.126, MM-GDINO-L 0.217, MM-GDINO-L
  mx 0.246 GPU-s/image → `eff3` 0.379, `five` 0.842. Below ~0.2 GPU-s/image the best full-test
  pipeline so far is `sam3_mx` (18.70 at 0.152).
- Cards written: pipeline_cards/{sam3,mmgdino_l,mmgdino_b,sam3_mx,eff3,five}.md; `eff3` recipe
  re-checked (re-running the fusion on dev gives byte-identical files).
- Teacher proposals on `train` for the distillation submitted (178747–51); verify jobs resubmitted
  with per-attempt vLLM logs kept (178753 122B, 178754/5 9B). All jobs pending (cluster full).

## 2026-11-19 WS D: what limits zero-shot (CPU analysis of full-test caches)
- Scripts `scripts/sota/analysis/`, outputs `analysis/` (summary.json, per_dataset.json, *.png).
- `five` 21.56: oracle re-scoring of its own boxes 45.0 (+23.5); snap matched boxes 35.0 (=AP50);
  oracle labels 28.3; all three 89.1. Union zs recall@0.5 86% class-agnostic / 79% same-class
  (top-100 per source). Limit = ranking/conventions >> naming > recall.
- Mini-test noise (1000 redraws): paired zs diff SD mt2 1.03 / mt5 0.67 / mt10 0.44 (95% ≈ ±2.0/±1.3/
  ±0.9); pipeline-dependent inflation (mt5 +4.7…+7.5) → treat |Δ|<2 on mt5 as inconclusive.

- 2026-11-19 (C) Agent dev pilot (dev10 = 2 valid images x 5 dev datasets, Sonnet 5.5): C1 prompt v1 45.5,
  v2 (always detect first, keep queries to min_score 0.05) 49.3 -> v2 frozen; C2 (reviews `five` top-40)
  v1 53.7, v2 (asks for tool checks) 52.6 and still 0 tool calls -> v1 frozen; merge factors flat on dev10,
  frozen f_drop 0.3, f_rest 0.1. Refs dev10: SAM 3 40.7, five 36.3 (n=10: noisy). ~15k tokens/image incl.
  cache, ~$0.03/image API-equivalent, 1-2 tool calls/image. Sonnet C1+C2 mt2 launched.

## 2026-11-20 (manager): GPT/Qwen agents, verifier stopped, distillation, reports
- GPT-5.6 agent mt2 stopped by the ChatGPT usage limit (C1 61, C2 56 audited images; 5 void = rc 1 at the cutoff,
  no sandbox breach). Same 56 images: C1 42.36, C2 raw 43.53, C2 merged 47.16, Sonnet C1 42.89 / C2m 43.74,
  five 40.54, SAM 3 28.24 (results/agent_gptsub_*).
- Qwen3.6-35B agent: C1t mt5 23.49 / mt2 26.27 (500/200 images, 0 void); C2 stopped at 191 images when its job
  ended (END line ends the queue job early): merged 37.81 vs five 36.87 on those images.
- Verifier on test abandoned after 6 failed jobs (122B engine deaths, 9B hangs): coverage 72 / 73 of 100.
- Distillation teacher = five:5 + mllm_q122:1 on train; dev tau 0.2/0.25/0.3 = 16.97/18.75/19.73 -> 0.3 frozen;
  100-dataset students running (180008/9). Reports: report/REPORT_FULL.md, report/REPORT_SUPERVISORS.md.

## 2026-11-21 (B) MLLM levers round 2 (details: ws/B.md)
- Prompt v2 (class names as JSON list) + Mistral L4 `reasoning_effort low` + lenient label parse, frozen on dev (17.54 vs v1 16.10).
  Full test ML4 v2 alone **16.48** (best single zero-shot model); `five`+ML4 25.77; **`five`:5 + Qwen122:1 + ML4:1 = 26.52**
  (AP50 44.22; previous best 24.14; card pipeline_cards/five_q122_ml4v2.md; results/zs_five_q122_ml4v2_all_test.json). $50 API.
- mt5: Sonnet v2 alone 30.83 (v1 29.73; peixos-fish 0 -> 27.3, orgharvest 0 -> 10.8); `five`:5 + Sonnet v2:5 + ML4:1 = **37.24**
  (round-1 best 35.88). results/B/B2_five_sonnetv2_ml4_mt5_all_test.json.
- Dropped: tiling (mt5 +0.35), ML4 set-verifier (+1.2 dev50, no stacking with Sonnet boxes), guided re-scoring (test -1.25).
- (B, 2026-11-21) + GLM 5.3 flash v2 boxes as a 4th source (dev 25.46 vs 25.01): full test **27.35** (AP50 45.85, mt5 35.05),
  GLM v2 alone 13.07; results/zs_five_q122_ml4v2_glmv2_all_test.json, card five_q122_ml4v2.md §13. $17.5 API.
- 2026-11-21 manager: GPT-5.6 agents finished on mt2 (200 images, 100 datasets). Scores: five 31.30, C1 33.68, C2 raw 34.63, C2 merged (f_drop 0.3, f_rest 0.1) 39.63. Same 200 images: five+q122+ML4v2+GLMv2 = 37.33. On the 187 Sonnet images: GPT C1 33.82, C2m 38.83; Sonnet C1 35.64, C2m 37.49; five 30.93. results/M_mt2*_*.json
