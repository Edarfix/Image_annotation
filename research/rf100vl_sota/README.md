# RF100-VL SOTA hunt: status dashboard

> **Stale since 2026-11-03.** For the current state read [HANDOFF.md](HANDOFF.md) (rewritten
> 2026-11-26) and [results/README.md](results/README.md); the ranked full-test numbers are in
> [../../results/leaderboard.md](../../results/leaderboard.md).

**Agents: start with [HANDOFF.md](HANDOFF.md)** (state on 2026-11-02, jobs in flight, known problems; dashboard below updated 2026-11-03). **Read this first** (owner and agents). It holds the goal, the bar to beat, our best numbers,
the budget spent and the next steps. The detailed chronological log is [LOG.md](LOG.md); the
literature with sources is [literature.md](literature.md); the experiment plan is
[plan.md](plan.md).

Started 2026-10-31. Owner's brief (2026-10-31):
- Reach or beat the state of the art on RF100-VL (100 datasets, official test protocol),
  with a **zero-shot** pipeline and a **few-shot** (10-shot) pipeline.
- Two flavours of each: **efficient** (small model, good accuracy) and **top** (best accuracy,
  whatever the cost).
- Budget: at most **200 B200 GPU-hours**; at most **$100** on the Mistral API (GLM 5.3 and
  Mistral Large 4); Anthropic models only on a very few samples, through sub-agents.
- Allowed: Hugging Face MLLMs, small (few-shot) fine-tuning, sub-agents.
- Added 2026-11-01: a clean **results folder** with a **notebook** that shows the task (example
  images, the 10-shot sets), the results of every pipeline, and explains how each pipeline works
  and why it performs as it does → [report/rf100vl_sota_report.ipynb](report/rf100vl_sota_report.ipynb).

## Folder layout

| Path | Content |
|---|---|
| `README.md` | this dashboard |
| `LOG.md`, `plan.md`, `literature.md` | chronological log, plan, literature with sources |
| `report/rf100vl_sota_report.ipynb` | **the report notebook**: built and executed by `uv run --group report python scripts/sota/make_report.py`; it only reads `results/` and the caches, so it computes no new numbers (AGENTS.md rule 7) |
| `results/*.json` | every reported number: one `evaluate.py` output per pipeline/split, with per-dataset and per-domain mAP |
| `name_expansions/` | LLM class-name expansions (zero-shot, names only) |
| `lists/` | dataset lists (dev = 5 datasets for global tuning, all = 100) |
| `api_usage.jsonl`, `gpu_hours.sh` | budget tracking |

## Bar to beat (RF100-VL test, mean mAP over 100 datasets)

| Setting | Best published | mAP | Source |
|---|---|---:|---|
| zero-shot | MM-Grounding-DINO-L | 15.7 | RF100-VL paper; FT-FSOD Tab. 3 |
| zero-shot | SAM 3 | 15.2 (14.3 in FT-FSOD's run) | SAM 3 paper |
| zero-shot | Gemini 2.5 Pro | 13.3 | Roboflow blog |
| 10-shot | FT-FSOD (fine-tuned MM-GDINO-L) | **41.9** | arXiv 2603.28182 Tab. 3 |
| 10-shot | SAM 3 fine-tuned | 35.7–36.5 | FT-FSOD Tab. 3; SAM 3 paper |

## Leaderboard: published state of the art and ours (RF100-VL test, 100 datasets, mean mAP)

There is no official RF100-VL leaderboard: [rf100-vl.org](https://rf100-vl.org) only links to the
[EvalAI challenge](https://eval.ai/web/challenges/challenge-page/2459/leaderboard), which uses the
20-dataset subset RF20-VL (not comparable). Published numbers below come from the papers.
**Ours** = measured with `scripts/sota/evaluate.py` (official protocol, maxDets 500); only test
numbers are ranked, dev-only pipelines are listed under "Our results".

Zero-shot (class names only):

| Rank | Method | mAP | Source |
|---:|---|---:|---|
| 1 | **Ours: `five`** (WBF of SAM 3, MM-GDINO-L, MM-GDINO-B + LLM-expanded names) | **21.56** | results/zs_five_all_test.json |
| 2 | **Ours: `eff3`** (efficient, 3 sources) | 20.07 | results/zs_eff3_all_test.json |
| 3 | Ours: MM-GDINO-L raw (reproduction) | 15.86 | results/zs_mmgdino_l_all_test.json |
| 4 | MM-Grounding-DINO-L | 15.7 | [RF100-VL paper](https://arxiv.org/abs/2505.20612); [FT-FSOD](https://arxiv.org/abs/2603.28182) Tab. 3 |
| 5 | Ours: SAM 3 raw (reproduction) | 15.37 | results/zs_sam3_all_test.json |
| 6 | SAM 3 | 15.2 (14.3 in FT-FSOD's run) | SAM 3 paper; FT-FSOD Tab. 3 |
| 7 | Gemini 2.5 Pro | 13.3 (11.6 in the RF100-VL paper) | Roboflow blog; RF100-VL paper |
| 8 | Detic (Swin-L) | 9.5 | FT-FSOD Tab. 3 |
| 9 | Qwen2.5-VL-72B | 5.6 | RF100-VL paper |

10-shot (names + 10 labelled shots per class):

| Rank | Method | mAP | Source |
|---:|---|---:|---|
| 1 | FT-FSOD (MM-GDINO-L, progressive fine-tuning + hybrid ensemble decoder) | **41.9** | [FT-FSOD](https://arxiv.org/abs/2603.28182) Tab. 3 |
| 2 | **Ours: few-shot top** (WBF ft-MM-GDINO-B + ft-MM-GDINO-L + `five`, 2:2:1) | **40.97** | results/fs_bl_five_all_test.json |
| 3 | Ours: WBF ft-B + ft-L | 39.38 | results/fs_bl_0.7_all_test.json |
| 4 | **Ours: few-shot efficient** (WBF ft-B + `eff3`, 4:1) | 37.49 | results/fs_b_eff3_4_all_test.json |
| 5 | SAM 3 fine-tuned | 36.5 (35.7 in FT-FSOD's run) | SAM 3 paper; FT-FSOD Tab. 3 |
| 6 | Ours: ft-MM-GDINO-L v2 (plain per-dataset fine-tuning) | 34.52 | results/fs_ft_l_v2_all_test.json |
| 7 | Ours: ft-MM-GDINO-B v2 | 33.76 | results/fs_ft_b_v2_all_test.json |
| 8 | MM-Grounding-DINO-L fine-tuned | 33.6 | FT-FSOD Tab. 3 |
| 9 | Detic (Swin-L) fine-tuned | 22.8 | FT-FSOD Tab. 3 |

Pending on test (dev numbers in "Our results"): zero-shot `five` + Qwen3.5-122B verifier (dev
24.35) and + MLLM-alone boxes (dev 25.16); few-shot top + Qwen3.6-35B verifier (dev odd half
44.79 vs 43.53 without), the candidate to pass FT-FSOD.

Context only, fully supervised (full training sets, not our setting): RF-DETR 57.7 (N) to
63.2 (2XL), SAM 3 full fine-tuning 61.6 ([RF-DETR](https://arxiv.org/abs/2511.09554)).

## Our results (test split, 100 datasets, unless marked "dev")

| Pipeline | Setting | Flavour | mAP | Run / script | Date |
|---|---|---|---:|---|---|
| SAM 3 raw, batched (`propose.py sam3`) — reproduction (published 15.2) | zero-shot | efficient | 15.37 | results/zs_sam3_all_test.json | 2026-10-31 |
| MM-GDINO-L raw (transformers 4.57.6) — reproduction (published 15.7) | zero-shot | — | 15.86 | results/zs_mmgdino_l_all_test.json | 2026-10-31 |
| MM-GDINO-B raw | zero-shot | efficient | 13.51 | results/zs_mmgdino_b_all_test.json | 2026-10-31 |
| WBF `five` (SAM 3, MM-GDINO-L, MM-GDINO-B, + SAM 3 / MM-GDINO-L with Mistral-expanded names), no verifier (held-out 95: 21.66) | zero-shot | top (stage 1) | **21.56** | results/zs_five_all_test.json; `zs_top.sh test all fuse` | 2026-10-31 |
| Efficient fusion `eff3` (SAM 3 + SAM 3 mx + MM-GDINO-B), no verifier | zero-shot | efficient | 20.07 | results/zs_eff3_all_test.json | 2026-10-31 |
| ft-MM-GDINO-B v2 (10-shot fine-tuning) | few-shot | — | 33.76 | results/fs_ft_b_v2_all_test.json | 2026-11-02 |
| ft-MM-GDINO-L v2 | few-shot | — | 34.52 | results/fs_ft_l_v2_all_test.json | 2026-11-02 |
| WBF ft-B + ft-L | few-shot | — | 39.38 | results/fs_bl_0.7_all_test.json | 2026-11-02 |
| WBF ft-B + ft-L + zero-shot `five` (2:2:1), no verifier (held-out 40.73) | few-shot | top (stage 1) | **40.97** | results/fs_bl_five_all_test.json | 2026-11-02 |
| WBF ft-B : eff3 = 4:1 | few-shot | efficient | 37.49 | results/fs_b_eff3_4_all_test.json | 2026-11-02 |
| *(pending)* `five` + Qwen3.5-122B verifier (dev 24.35). First run void (84% silent failures, deleted); rerun 162735–8 covers 60/100 datasets (2026-11-03) | zero-shot | top | — | `zs_top.sh test all score` once 100/100 | — |
| *(pending)* `eff3` + Qwen3.5-9B verifier (dev 22.68); 47/100 datasets verified | zero-shot | efficient | — | HANDOFF §3 B | — |
| *(pending)* few-shot top + Qwen3.6-35B verifier (dev odd 44.79); 25/100 datasets verified | few-shot | top | — | HANDOFF §3 C | — |
| *(not run)* `five` + Qwen3.5-122B verifier + Qwen3.5-122B MLLM-alone boxes as a 6th source (dev **25.16**) | zero-shot | top | — | needs `mllm_detect.sbatch` on test | — |

Dev (valid split of the 5 dev datasets), zero-shot:

| Pipeline | dev mAP |
|---|---:|
| SAM 3 | 16.22 |
| MM-GDINO-L (transformers 4.57.6) | 14.72 |
| MM-GDINO-B | 14.19 |
| GDINO-B (IDEA) | 10.61 |
| WBF SAM 3 + MM-GDINO-L (IoU 0.7) | 17.87 |
| WBF SAM 3 + MM-GDINO-B | 17.61 |
| WBF SAM 3 + MM-GDINO-L + MM-GDINO-B | 18.47 |
| SAM 3 with LLM-expanded names (`sam3_mx`) | 17.87 |
| WBF sam3_mx + MM-GDINO-L + MM-GDINO-B (`three_mx`) | 20.32 |
| WBF of 5 sources (`five`: + plain SAM 3, + MM-GDINO-L mx) | 20.35 |
| `three` + Qwen3.6-35B-A3B verifier (top-30, α 0.25, p_rest 0.2) | 20.57 |
| `five` + Qwen3.6-35B-A3B verifier, crop prompt (α 0.25, p_rest 0.05) | 23.07 |
| `five` + Qwen3.6-35B-A3B verifier, prompt with descriptions (frozen in `zs_top.sh`) | **23.78** |
| `five` + Qwen3.5-122B verifier (top) | 24.35 |
| **New 2026-11-02 (tests A/B, LOG 2026-11-02 evening):** | |
| SAM 3 with GLM-5.3-expanded names, self-WBF (vs 17.87 with Mistral's) | 17.97 |
| SAM 3 with Claude-Opus-5.5-expanded names, self-WBF | 19.38 |
| `five` with GLM 5.3 names instead of Mistral's | 19.70 |
| `five` with Claude Opus 5.5 names instead of Mistral's | 19.96 |
| `five` + GLM and Claude name sources (9 sources) | 20.21 |
| Qwen3.5-122B alone (MLLM-alone detection, `mllm_detect.py`) | 17.07 |
| Qwen3.5-9B alone | 16.90 |
| `five` (weight 5) + Qwen3.5-9B MLLM-alone boxes (weight 1), WBF 0.7 — no verifier | 22.87 |
| `five` (weight 5) + Qwen3.5-122B MLLM-alone boxes (weight 1), WBF 0.7 — no verifier | 23.74 |
| `five` + 122B verifier, then + Qwen3.5-122B MLLM-alone boxes (5:1) | **25.16** |

MLLM-alone detection, same images for every model (first 50 valid images of each dev
dataset = "dev50"; Claude only on apoce's 50), mAP (`mllm_bench.py`,
results/mllm_bench_dev.json). One call per image, class names only, confidence asked in the answer:

| Model | dev50 | apoce50 |
|---|---:|---:|
| SAM 3 (detector, reference) | 16.05 | 20.90 |
| MM-GDINO-L (detector, reference) | 14.94 | 20.21 |
| Qwen3.5-122B-A10B | **18.78** | 23.36 |
| Qwen3.5-9B | 17.88 | 22.74 |
| GLM 5.3 flash (API, pixel coordinates) | 17.87 | 25.73 |
| Qwen3-VL-30B-A3B | 17.12 | 27.53 |
| Qwen3.6-35B-A3B | 16.86 | 25.61 |
| Mistral Large 4 (API, answers 0–1000 whatever the prompt) | 15.27 | 16.29 |
| Claude Sonnet 5.5 (sub-agent) | — | **37.42** |
| Claude Opus 5.5 (sub-agent) | — | 35.89 |

apoce50 holds only 60 objects: the Claude lead is large but measured on one dataset.
| **Distilled**: one MM-GDINO-B fine-tuned on the top pipeline's pseudo-labels of the unlabelled `train` images (τ 0.25; zero-shot + unlabelled images) | 20.85 |

Dev, few-shot (10-shot fine-tuning, sub-agent prototype; valid split, odd-id half held out):

| Pipeline | full valid | odd half |
|---|---:|---:|
| MM-GDINO-B fine-tuned v1 | 29.23 | 33.33 |
| MM-GDINO-B fine-tuned v2 | 36.45 | 38.88 |
| MM-GDINO-L fine-tuned v2 | — | 37.67 |
| WBF ft-B + ft-L + `five` (2:2:1) | — | 43.53 |
| … + Qwen3.6-35B verifier (α 0.25) | — | **44.79** |

## Budget spent

| Resource | Used | Cap | How measured |
|---|---:|---:|---|
| B200 GPU-hours (from 2026-10-31) | 116.4 (2026-11-03); 14 test verify jobs ran to their 3 h limit (≈45 h) | 200 | `research/rf100vl_sota/gpu_hours.sh` (sacct) |
| Mistral API ($) | ≈8 upper bound (1.4M in + 1.7M out tokens, Large 4 + GLM 5.3, at Large 4's $1.36/$4.18 list price; GLM's price not checked) | 100 | `api_usage.jsonl` |
| Anthropic sub-agent benchmarks | ≈530k tokens: verifier bench (Opus, Haiku, 232k), name expansion (Opus, 78k), detection on apoce50 (Opus 113k, Sonnet 108k) | few samples | LOG.md 2026-11-02 |

## Next steps

See [HANDOFF.md](HANDOFF.md) and [plan.md](plan.md). State on 2026-11-03:
- reproductions done (SAM 3 15.4 vs 15.2, MM-GDINO-L 15.9 vs 15.7; fine-tuned MM-GDINO-L 34.5 vs 33.6);
- the three verifier test runs are incomplete (60 / 47 / 25 of 100 datasets): resubmit with a longer `--time`, they resume;
- new on dev: MLLM-alone boxes as an extra fusion source (+3.4 without verifier, 25.16 with it): to run on test;
- agent + SAM 3 prompt loop (few-shot, `agent_sam3.py`, notes in `agent_sam3/NOTES.md`): code written, not run (server job timed out).
