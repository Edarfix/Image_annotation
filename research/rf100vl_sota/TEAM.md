# Team board (brief of 2026-11-19)

Manager: main Claude Code session. Brief: [BRIEF_2026-11-19.md](BRIEF_2026-11-19.md). Pipeline
cards: [pipeline_cards/README.md](pipeline_cards/README.md). Budget: `bash budget.sh`.

## Workstreams

| WS | Scope | GPU-h share | Paid API share | Subscription use |
|---|---|---:|---:|---|
| A (open/GPU) | Open-model pipelines on the **full test**: finish the pending runs (MLLM-alone Qwen boxes, verifier), the `five + MLLM` fusion, an efficiency (mAP vs GPU-s/image) Pareto and the most efficient pipeline | 110 | $20 | none |
| B (MLLM zero-shot) | One-call MLLM detection: Claude Sonnet / Opus 5.5 (no tools), GPT-5.6 (codex), GLM 5.3 flash, Mistral Large 4, open Qwen; prompt calibrated on dev; mini-test mt5 | 15 | $80 | Claude, OpenAI: mt5 |
| C (agents) | Sandboxed agent with SAM 3 + chosen tools (zoom, box overlay, ...): Claude Sonnet / Opus, GPT, and an open-model agent; dev pilot, then mt2 | 35 | $30 | Claude, OpenAI: mt2 |
| D (limitations) | CPU-only analysis: recall ceilings, error decomposition, oracle studies, per-dataset distribution, mini-test vs full-test agreement; "what limits performance" | 0 | 0 | a few images viewed |
| reserve | manager | 40 | $70 (to $270 max) | |

## Status log (newest first)

- 2026-11-20 evening: improvement round (BRIEF_2026-11-20.md). WS-A GPU levers (box tightening, verifier, distillation),
  WS-B MLLM levers (prompt v2 JSON names, tiling, MLLM re-scoring, Mistral L4 full test), WS-C results/README.md +
  methods/*.md + executed notebooks. Lab notebooks: ws/{A,B,C}.md. Manager: GPT agent mt2 resume (SAM 3 server 180129),
  STORY.md for the owner.

- 2026-11-20 ~15:30: reports written (report/REPORT_FULL.md, report/REPORT_SUPERVISORS.md). GPT agent stopped by
  the ChatGPT usage limit (56 images); Qwen agent C1t mt5 done, C2 partial; verifier abandoned on test;
  distillation (tau 0.3 from dev) running on 100 datasets (180008/9). Pending: student full-test score.

- 2026-11-20 ~11:00 (new session; all sub-agents were killed by the token limit; **owner: no Claude
  evaluation unless asked**; the manager now runs the remaining work alone). State found: B scored
  Sonnet (mt5 complete) and Opus (463/500 mt5) MLLM-alone; GPT/GLM/ML4/Qwen mt5 runs complete
  (scored by the manager: results/B/summary_mt{5,2}.json); C Sonnet agents C1 187/200, C2 183/200
  mt2 images; Qwen3.6-35B agent dev50 variants (8) ran; the GPT agent never ran (wrong default
  --model "sonnet" passed to codex — fixed by passing --model gpt-5.6-sol). Verify jobs 178753–5
  failed (122B engine death, 9B hang) → retried with --enforce-eager, concurrency 32 (179739–41).
  Launched: Qwen agent C1t/C2 on mt5 (179751), GPT agent C1/C2 on mt2 (login node, codex),
  Qwen3.5-122B MLLM boxes on train (179752, distillation teacher = five:5 + mllm_q122:1).

- 2026-11-19 ~14:45: **owner order: stop all Anthropic-model pipeline runs** (5-hour window ~75% used);
  keep completed results. Manager killed: B Opus MLLM mt5/mt2 (mt2_opus.sh, claude_cli), B Sonnet
  set-verifier dev (sv_dev.sh claude part), C Sonnet agents C1/C2 mt2 (agent_run.py --agent claude).
  A 6-h watchdog kills any new `claude -p --model` process. Claude baselines will be reported on
  the images completed before the stop (partial coverage, stated in the cards). Non-Claude runs
  (GPT, GLM, Mistral, Qwen, GPU jobs) continue.

- 2026-11-19 14:00: the Claude subscription 5-hour cap stopped WS-A/B/C (sub-agent reasoning + claude -p
  share it). GPU jobs kept running (8 running; 5.8 GPU-h used). WS-B and WS-C resumed with
  token-thrift rules: short turns; heavy runs on GPT/API/Qwen; Claude Sonnet mt5 (MLLM), Sonnet
  mt2 (agent), Opus on mt2 / a 50-image nested subset only. WS-A to be resumed when its jobs end.

- 2026-11-19 ~15:00: **WS-D done** → analysis/ANALYSIS.md (written by the manager from summary.json;
  the harness blocks sub-agents from writing report .md files). Main result: scoring is the
  dominant limit (oracle re-score of `five` 45.0 vs 21.56), then box extent/conventions, naming
  (+6.7), recall (union 86%). Mini-test noise: mt5 ±1.3 (treat <2 as inconclusive), mt2 ±2.0 (<3).
  Steers sent: WS-C makes "agent reviews `five` proposals" (C2) first-class; WS-B adds a one-call
  "MLLM set-verifier" of `five`'s top-K boxes.

- 2026-11-19 ~14:40: all 14 rfvl_ jobs pending (cluster busy, first start est. 15:10). Manager set
  nice=200 on WS-A jobs so WS-C's SAM 3 server (agent pilot, a required baseline) and WS-B's job go
  first. WS-A: cards for sam3/mmgdino_l/mmgdino_b/sam3_mx/eff3/five written; distillation plan ≈16
  GPU-h. WS-C: MCP harness built, sandbox checked with a mock detector. Spend: $0.18 API, Claude
  ≈$5 API-equiv (calibration), GPT 102 calls.

- 2026-11-19: brief written; mini-test lists made; `evaluate.py --images`; `budget.sh`; probes of
  `claude -p` and `codex exec` with an image OK. Workstreams A–D launched.
- 2026-11-21 00:15 manager: A and B were cut by the Claude 5-h limit at ~20:00, then relaunched via SendMessage. GPT agents were cut by the ChatGPT limit at c1 117/200 and c2 110/200 (2+2 quota-cut records dropped, .bak_20261121). Auto-resume (bg b22uims5k) runs on SAM 3 server 180505 (afterany:180129, 6 h).
- 2026-11-21 01:50 manager: GPT resume ran 01:40-01:49 and hit the ChatGPT limit again (reset 06:40). Progress: c1 172/200, c2 153/200 (7 quota-cut records dropped). Server 180505 cancelled; new server 180611 --begin 06:30, then auto-resume.
- 2026-11-21 12:40 manager: GPT agents complete (c1/c2_gpt_mt2 200/200; server 180920 cancelled). Scored: see LOG.md. Merged with agent_merge.py --f-drop 0.3 --f-rest 0.1.
