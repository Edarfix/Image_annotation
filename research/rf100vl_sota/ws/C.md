# Workstream C lab notebook (documentation with figures), append-only

Scope (BRIEF_2026-11-20.md): `results/README.md`, `results/methods/*.md`, executed notebooks
`results/notebooks/*.ipynb` with images of predictions and failure modes. CPU only, from cached
predictions (`cache/sota/{proposals,fused,agent_c,verify}`); no model, API or subscription call.

## 2026-11-20 start
- Sources read: BRIEF_2026-11-20, report/REPORT_FULL.md (source of truth), analysis/failures/FAILURES.md,
  analysis/ANALYSIS.md, prompt files (scripts/sota/prompts/, agent_c/prompts/), LOG.md (verifier bug).
- Cache map used by the notebooks (checked on disk):
  - detectors: proposals/{sam3,mmgdino_l,mmgdino_b}, fused/{sam3_mx_self,eff3,five};
  - MLLM alone (mt5): proposals/mllm_B_{sonnet,opus,gpt,glmf,ml4,q3vl30}; full test: proposals/mllm_{q122,q9};
  - five + MLLM: fused/B_five_B_<m>_w{1,5} (mt5), fused/five_mllmq122, fused/eff3_mllmq9 (full test);
  - verifier: verify/q122_five_desc (72/100 test datasets complete, P(yes) of five's top-30);
    fused/five_q122 test files are from 2026-11-02 and partly built on the void verifier answers
    (LOG.md 2026-11-02) -> NOT used; the notebook recomputes s^0.75 p^0.25 from fused/five + P(yes);
  - agents: agent_c/{c1,c2}_sonnet_mt2, c2_sonnet_mt2_m0.3_0.1, c1_gpt_mt2, c2_gpt_mt2_m0.3_0.1,
    q36_c1t_mt5, q36_c2_mt5_m0.3_0.1; tool logs in transcripts/<ds>__test_<id>.tools.jsonl;
  - distillation: proposals/ft_mmgdino_b_dist5q_t0.3 (dev valid only so far).

## 2026-11-20 deliverables (first build)
- Code: `results/notebooks/viz.py` (shared loading/plotting), `results/notebooks/build.py` (cells +
  nbclient execution). Rebuild: `.venv-x86/bin/python research/rf100vl_sota/results/notebooks/build.py [names]`
  (≈ 1 min for all, CPU, no model call). Sizes 0.2–1.1 MB per notebook.
- Notebooks: 00_overview, 01_detectors_fusions, 02_mllm_alone, 03_five_plus_mllm, 04_verifier,
  05_agents, 06_distillation, 07_failure_modes (atlas: opposite errors, loose boxes @IoU .75,
  extent pylon/water-meter/stomata, code names mahjong/ufba-425, dense football/airport/recode-waste,
  prompt bug peixos-fish/orgharvest with raw answers, agent transcripts deepfruits & pylon, hopeless
  canalstenosis/xray/nih-xray). Each ends with a "Pending / to refresh" cell = `viz.new_results()`
  (every results JSON newer than 2026-11-20 17:00).
- Docs: `results/README.md`, `results/methods/{detectors_fusions,mllm_alone,five_plus_mllm,verifier,agents,distillation}.md`.
  All numbers copied from REPORT_FULL.md / FAILURES.md / ANALYSIS.md or read from results JSONs.
- New derived file: `report/dist_docs.json` (dist_report.py on MM-GDINO-L/B, sam3_mx, eff3 full test,
  mt5 detectors, Opus 463 subset, five+Q3VL30/Q9, agent subsets).
- Image choices: showcase = mt2 images of 7 domains (zebrasatasturias/16, invoice-processing/6,
  aquarium-combined/61, aircraft-turnaround-dataset/6, dentalai/121, everdaynew/1, actions/205).
  Football loose-box claim (AP75 28.6 vs 87.6) is per dataset; single images do not show it at top-N,
  so the IoU-0.75 figure uses signatures/2, wildfire-smoke/29, grapes-5/21 and football is shown as dense (test/71).
- Diagnostics computed in notebooks (not reported metrics): P(yes) histogram TP vs FP (04 §3),
  size ratio top-10/GT per dataset (01, 07), agent behaviour stats from records.jsonl (05 §3:
  adds Qwen C2 = 8.4 calls/img, 58 s/img on 191 images, not in REPORT_FULL).
- Lint: ruff check/format on viz.py/build.py; remaining E501 are inside notebook-cell strings of build.py, RUF001 (×, −, – in labels).
- To refresh when A/B report: README §3/§8, methods/{five_plus_mllm,verifier,distillation,mllm_alone}.md
  §Pending, then rebuild; add new pipelines to `viz.PIPES` (cache path) to draw their boxes.

## 2026-11-21 refresh 1: workstream B round 2 (B finished)
- Sources: ws/B.md, pipeline_cards/five_q122_ml4v2.md §13, results/zs_*{ml4v2,glmv2}*, results/B/B2_*.
- viz.PIPES += Sonnet v2 (proposals/mllm_B2_sonnet_v2, mt5), ML4 v2 (mllm_B2_ml4_v2low), GLM v2 (mllm_B2_glm_v2),
  five+ML4v2 (fused/five_mllmml4v2), five+Q122+ML4v2 (fused/five_q122_ml4v2), "4-source best"
  (fused/five_q122_ml4v2_glmv2), five+Sonv2+ML4 (fused/B2mt_five_son2v_ml4; matched to
  B/B2_five_sonnetv2_ml4_mt5 by mtime, 2026-11-20 18:30). new_results cutoff -> 2026-11-21 01:45.
- build.py: 00 tables + gallery column "4-source best"; 03 new §6 (round-2 tables, scatter/delta vs best,
  images, prompt bug v1 vs v2: raw answers + boxes on peixos-fish/97, orgharvest/10 + per-dataset table).
- New report/dist_docs_b2.json (dist_report.py: ML4v2, GLMv2, fusions, Sonnet v2 mt5): 4-source median 23.0, 3 ds < 1.
- Docs: README headline/§3.1/§3.2/§3.4/§5/§6/§7/§8; methods/mllm_alone.md §2b/§7/§8/§10;
  five_plus_mllm.md headline/§5b/§9; verifier.md §8 (set-verifier dropped).
- Rebuild: 8 notebooks, 0 errors, all figures present (03: 12 images, 1.34 MB). Only pending row: distilled student (A).
