# Workstream B lab notebook (MLLM levers), append-only

Sets: dev = 472 valid images of the 5 dev datasets; dev50 = `lists/B_dev10_valid.json` (10 valid images
per dev dataset, 50 images; historically called "B_dev10"); mt5 = `lists/mt5_test.json`.
References on dev50: `five` 28.29, Sonnet alone 34.42, `five`+Sonnet W5 41.40 (results/B/*_B_dev10_dev_valid.json).
Full dev: `five` 20.35 (results/fz_five_dev_valid.json).

## 2026-11-20 start of round 2

Prior state (round 1, not scored before): set-verifier v1 (`mllm_setverify.py`, five top-K drawn as
numbered boxes, one call/image) on dev50 = `fused/devA_five_mx`; grid logs `logs/rfvl_B/sv_grid_*.log`:
- Sonnet lin K30 alpha 0.5 p_rest 0.05: 33.77 (five 28.29, +5.5);
- GLM 5.3f lin K30 alpha 0.25: 30.00 (+1.7);
- GPT answers cached (setver_dev_gpt), not graded.
Design choices for round 2: `question.txt` Q-B20..Q-B23.

### Idea 1: prompt v2 (class names as a JSON list)
Hypothesis: v1's `'a, b'` makes models return the joined string as one label (whole datasets lost on
test: orgharvest, peixos-fish, train, stomata-cells, canalstenosis, water-meter). v2 =
`prompts/mllm_detect_v2.json` (names_format json; "Use exactly one of the category names of this list").
Code: `mllm_detect.py` `fmt_names()` (also used by `mllm_setverify.py`).
Command: `logs/rfvl_B/r2_dev_prompt.sh` (Mistral L4, rel1000_explicit, full dev, tags B2_ml4_v1_dev / B2_ml4_v2_dev).
- Side check (box-key convention): Mistral L4 answers `box_2d` in 96% of boxes (prompt asks `bbox_2d`), which in
  Gemini's convention is [y, x, y, x]. Reparse of the older dev run (250 dev images, list
  `lists/B2_dev_ml4old_valid.json`): xy 15.27 vs yx 0.45 -> xy is right, no bug. DROP.
  (results/B/B2_ml4old_rel1000_{explicit,yx}_B2_dev_ml4old_dev_valid.json)
- Side lever (parse only): lenient label matching `mllm_detect.py --lenient` (`match_label`: exact, then
  singular/plural, then the unique class name contained in the label; ambiguous -> dropped). Motivation: on
  mt5 v1 ML4 answers "bee" for `bees`, "open stoma" for `open`; 1.6% of boxes invalid overall.
- GPT set-verifier v1 (round-1 cache, now graded, dev50): geo a0.25 30.99, lin a0.75 30.21 (five 28.29).
- Lenient labels, mt5 (test, rule fixed a priori, reparse of the round-1 ML4 v1 answers, no call): 22.33 -> 22.80
  (bees 5.9->23.3, wb-prova 16.6->32.0, water-meter 33.5->38.4, stomata-cells 9.4->18.5, no dataset lower).
  results/B/B2_ml4_v1len_mt5_all_test.json. KEEP as the parse default for round-2 runs (dev no-harm check pending).

### Idea 3b: MLLM-guided re-scoring of `five` (new, CPU only): `scripts/sota/mllm_guided.py`
Hypothesis: WBF averages the loose MLLM box into the tighter `five` box and halves single-source scores; keeping
`five`'s coordinates and only re-scoring (s' = (1-a) s + a q, q = MLLM score of a same-class MLLM box at IoU >= t),
plus MLLM-only boxes at g * m, should do at least as well.
Grid (t 0.3/0.5/0.7, a 0.3-0.9, g 0-1, one2one on/off), logs `logs/rfvl_B/r2_guided_*`:
- Sonnet, dev50: best 41.42 (t0.3 a0.3 g0.6) vs WBF W5 41.40 -> tie. g matters most (g=0: 36.6): Sonnet-only boxes are worth +5.
- Qwen 122B, full dev: best 24.75 (t0.3 a0.9 g0) vs WBF W1 23.74 -> +1.0; one2one always worse.
- Shared config t0.3 a0.3 g0.3: Sonnet 41.36, q122 24.68. FROZEN as the "guided" recipe.
- Also: Sonnet set-verifier re-scored five + Sonnet boxes (WBF W5/W10) = 40.65/40.73 < 41.40: set-verifier does
  not stack with the Sonnet boxes on dev50.
- Full test (frozen shared config, `logs/rfvl_B/r2_guided_q122_test.sh`): `five` + Qwen122 guided = **22.89** (AP50 37.00)
  vs WBF `five_mllmq122` 24.14 -> -1.25 on test although +0.9 on dev. DROP guided. Likely reason: on test `five`'s top
  boxes are 1.6x too large (FAILURES.md mode 3); WBF averages them with the tighter MLLM box, guided keeps them.
  results/B/B2_five_q122_guided_all_test.json (+ _mt5/_mt2 when scored).

### Idea 3: Mistral L4 as set-verifier -> DROP (cost/failure)
`logs/rfvl_B/r2_sv_ml4.sh` (dev50, v1 and v2 set-verifier prompts): Mistral Large 4 is a reasoning model on the API
(reasoning_effort default; "none" is refused, only low/medium/high); on the 30-box list it spent the whole 8192-token
budget reasoning on 16/37 calls (empty answer, $0.034 each). Killed after 37 calls. Not graded.
Found at the same time: ML4 detection also reasons (mean 545 reasoning tokens/image on dev, some calls 8191 = empty
answer) -> new lever: `--effort low` (cheaper, faster, fewer empty answers). Run: `logs/rfvl_B/r2_dev_low.sh`.

### Idea 1 result (dev) + effort lever
Mistral L4, rel1000_explicit, same images (all 472 dev images except paper-parts: 79 of 175 common, default-effort
runs stopped there to save time), mean over 5 datasets, script `scripts/sota/tmp/b2_cmp.py`:
| config | 2024-frc | apoce | vale | ufba | paper (79) | mean |
|---|---:|---:|---:|---:|---:|---:|
| v1, effort default | 3.62 | 15.27 | 46.98 | 2.94 | 11.68 | 16.10 |
| v2, effort default | 3.72 | 14.62 | 43.46 | 2.73 | 14.09 | 15.73 |
| v2, effort low | 3.48 | 15.56 | 51.55 | 2.44 | 14.68 | **17.54** |
- v2 vs v1 on dev: -0.4 (noise; dev has no joined-string dataset) -> no harm, KEEP v2 (it fixes the test bug).
- effort low: +1.4 on dev, ~2x faster, 0.66k out tokens/image vs 1.1k, 1 empty (length) answer in 472 vs 15 in 376 -> KEEP.
- Full dev v2 low (472): alone 16.57 (lenient parse 16.48: no-harm), `five`+ML4 WBF W1 **24.20** / W2 23.85 / W5 23.10
  (five 20.35; five+Qwen122 W1 23.74). results/B/B2_ml4_v2low{,len}_dev_dev_valid.json, five+B2_ml4_v2low_dev_w*_dev_valid.json
- FROZEN (2026-11-20): ML4 `mistral-large-4`, prompt v2, `--effort low`, rel1000_explicit, max side 1280, temp 0,
  `--lenient`, fusion `five`:5 + ML4:1 (WBF IoU 0.7). Run: `logs/rfvl_B/r2_test_ml4.sh` (mt5 first, then full test,
  tag B2_ml4_v2low). Cost on dev: $0.0045/image at the upper-bound list price -> full test ~ $65.

### Idea 5 (new): stack several cheap MLLM sources in the WBF / stack the set-verifier
- dev50, `five` + ML4 v2low W1 = 32.80. Same, after a set-verifier re-scoring of `five` (round-1 cached answers):
  GLM 33.25, GPT 36.11, Sonnet 36.60 -> the set-verifier stacks with cheap ML4 boxes (+3.8 with Sonnet) but not with
  Sonnet boxes (40.65 < 41.40). The Sonnet boxes are the better use of a Sonnet call.
- dev50 three-way WBF: `five`:5 + Sonnet:5 + ML4:W -> W1 **44.02** / W2 42.99 / W5 41.09 (five+Sonnet 41.40, +2.6).
  Adding Qwen122:1 as a 4th source: 42.55 (worse). FROZEN: five:5 + Sonnet:5 + ML4:1 (mt5 eval with round-1 Sonnet v1 answers).
- full dev, no Claude: `five`:5 + ML4:W1 + Qwen122:W2 -> (1,1) **25.01** / (2,1) 24.34 / (1,2) 24.04 / (2,2) 24.23
  (five+ML4 24.20, five+Qwen122 23.74, five 20.35). FROZEN for the full test: five:5 + ML4:1 + Qwen122:1, IoU 0.7.
  (Fusing the dev two-stage `devB_five_q122_w1` with ML4 instead: 23.34, worse.)
  results/B/B2_five_ml4*_q*_dev_valid.json, B2_five_son*_ml4*_dev50_dev_valid.json

### mt5 results of the frozen round-2 configs (`scripts/sota/b2_mt_score.sh B2_ml4_v2low mt5`)
| pipeline | mt5 mAP | AP50 | round-1 reference (same images) |
|---|---:|---:|---:|
| ML4 v2 low (lenient) alone | 22.88 | 39.34 | ML4 v1 22.33 (v1 + lenient reparse 22.80) |
| `five`:5 + ML4:1 | 33.32 | 52.21 | five + ML4 v1 W1 33.88 |
| `five`:5 + Qwen122:1 + ML4:1 | **34.23** | 52.77 | five + Qwen122 W1 31.68 (+2.55) |
| `five`:5 + Sonnet:5 + ML4:1 | **37.11** | 58.33 | five + Sonnet W5 35.88 (+1.23, < 2: inconclusive) |
Results: results/B/B2_ml4_v2low_mt5_all_test.json, B2_five_ml4_B2_ml4_v2low_mt5_all_test.json,
B2_five_q122_ml4_B2_ml4_v2low_mt5_all_test.json, B2_five_son5_ml4_B2_ml4_v2low_mt5_all_test.json.
- Prompt v2 on the bug datasets (v1 / v1+lenient / v2 low): orgharvest 3.9/3.9/7.6, peixos-fish 12.9/12.9/16.6,
  water-meter 33.5/38.4/41.9, bees 5.9/23.3/23.1, stomata-cells 9.4/18.5/7.6, train 2.7, canalstenosis 0.
  Invalid-label boxes 1.6% -> 0.3%. Per-dataset swings of +-15 (5 images each, 43 wins / 43 losses): the prompt fix
  is real but small on mt5 for ML4 (+0.55 overall, inconclusive).
- Speed: low effort runs at ~3 images/s with 48 parallel requests (full test ~ 1.5 h).
- Sonnet confirmation of prompt v2 (dev50 = first 10 valid images per dev dataset, same as B_cal_sonnet_pixel):
  alone 34.55 (v1 34.42), five+Sonnet W5 41.19 (v1 41.40), five:5+Sonnet v2:5+ML4:1 42.45 (with v1 44.02) -> no
  harm; $0.62 for 50 images. Sonnet v2 mt5 launched: `logs/rfvl_B/r2_sonnet_v2_mt5.sh` (tag B2_sonnet_v2).
- **Sonnet v2 on mt5** (500 images, $5.43 API-equivalent): alone **30.83** (AP50 49.16; v1 29.73, +1.1);
  `five`:5 + Sonnet v2:5 = 36.18 (v1 35.88); `five`:5 + Sonnet v2:5 + ML4 v2low:1 = **37.24** (AP50 59.05; best mt5
  pipeline of the round, +1.36 over round-1 best five+Sonnet 35.88: inconclusive by the <2 rule, but consistent with
  dev50 +2.6/+1.3). Bug datasets v1 -> v2: orgharvest 0 -> 10.8, peixos-fish 0 -> 27.3, train 0 -> 3.8,
  stomata-cells 39.5 -> 27.6, water-meter 34.1 -> 33.9; 48 datasets up, 37 down.
  results/B/B2_sonnet_v2_mt5_all_test.json, B2_five_sonnetv2_w5_mt5_all_test.json, B2_five_sonnetv2_ml4_mt5_all_test.json

### Idea 2 result: tiling (a-priori config, Q-B21), mt5 -> DROP
`logs/rfvl_B/r2_tiles_mt5.sh`: 141 of 500 mt5 images judged crowded (ML4's own answer >= 8 boxes or truncated), 4 tile
calls each. ML4 alone 22.88 -> **23.23**, `five`+ML4 W1 33.32 -> **33.53**: +0.35 / +0.2, far inside the 2-point noise,
for 2.1x the calls on crowded images. Not run on the full test. Dev cannot calibrate it (sparse dev datasets).
results/B/B2_ml4_v2low_tiles_mt5_all_test.json, B2_five_ml4tiles_mt5_all_test.json

## 2026-11-21 (resumed after the Claude quota reset)
- Full test ML4 v2 low: 14,446 / 14,446 images, 0 failed calls (`logs/rfvl_B/r2_test_ml4.log`). Paid API total since
  11-19 now $63.48 (B round 2 ~ $60, upper-bound list prices). Scoring: `logs/rfvl_B/r2_fulltest_score.sh`.

### Idea 3 (set-verifier / re-scorer of `five`), final verdict on dev50 -> DROP
- ML4 set-verifier v2 with `--effort low --max-tokens 16384` (`logs/rfvl_B/r2_sv_ml4low.sh`, $0.61 for 50 images =
  $0.012/image, 2.4k out tokens; 0 truncated): five 28.36 -> lin a0.25 **30.55** / geo a0.25 29.95 (Sonnet v1: 33.77,
  GPT 30.99, GLM 30.00).
- Stacking: `five`(ML4-sv re-scored):5 + ML4:1 = 33.98 vs 32.80 without (+1.2); `five`(Sonnet-sv):5 + ML4:1 = 36.60.
- On top of the best pipeline (`five`:5 + Sonnet:5 + ML4:1 = 44.02): with Sonnet-sv re-scored `five` 43.30, with
  ML4-sv 42.61 -> the set-verifier does not stack once the strong MLLM's own boxes are in the fusion.
- Full test of the ML4 set-verifier would cost ~ $175 (> the B cap) for a +1.2 dev50 gain in the no-Claude pipeline.
  Not run on mt5 / test. Remaining value: only when no strong MLLM boxes are available.
  results/B/B2_devB2_five_sv*_son5_ml41_dev50_dev_valid.json

### Idea 4 result: full test (frozen on dev 2026-11-20, `logs/rfvl_B/r2_fulltest_score.sh`)
| pipeline | full test | AP50 | mt5 | mt2 | results |
|---|---:|---:|---:|---:|---|
| ML4 v2 low alone | 16.48 | 31.72 | 22.88 | 25.03 | results/zs_mllm_ml4v2_all_test.json |
| `five`:5 + ML4:1 | 25.77 | 43.24 | 33.32 | 37.28 | results/zs_five_mllmml4v2_all_test.json |
| **`five`:5 + Qwen122:1 + ML4:1** | **26.52** | 44.22 | 34.23 | 36.92 | results/zs_five_q122_ml4v2_all_test.json |
(previous full-test best `five`+Qwen122 24.14). Distribution: results/B/summary_B2_fulltest.json (median 22.2, 3 datasets
< 1). Card: pipeline_cards/five_q122_ml4v2.md. LOG.md line added.
- Usage back-fill: the killed runs (default-effort dev paper-parts, ML4 set-verifier v1/v2) had not logged their calls;
  added one api_usage.jsonl line from their caches ($5.68). B round-2 paid API total: ~ $66.6 (budget.sh $69.77 incl. $3.14
  before the round). Claude: Sonnet v2 dev50 $0.62 + mt5 $5.43 = $6.05 API-equivalent. GPU: 0. Codex: 0.

### Idea 6: a 4th cheap source, GLM 5.3 flash with prompt v2 (effort low, pixel coords, max_tokens 16384, lenient)
- Full dev (472): GLM v2 alone **17.08** (round-1 GLM v1 dev50 19.80, not comparable); 4-way WBF `five`:5 + Qwen122:1 +
  ML4:1 + GLM:W -> W0.5 25.47 / W1 **25.46** vs 3-way 25.01 (+0.46). Cost $0.56 for 472 images ($0.0012/image).
- FROZEN: five:5 + Qwen122:1 + ML4 v2:1 + GLM v2:1, IoU 0.7. Full test launched: `logs/rfvl_B/r2_test_glm.sh` (~$17).
  results/B/B2_glm_v2_dev_dev_valid.json, B2_five_q1_ml41_glm{0.5,1}_dev_valid.json
- Full test (`logs/rfvl_B/r2_test_glm.log`, 14,446 images, 0 failed): GLM v2 alone 13.07 (AP50 26.21, mt5 17.86);
  **4-way 27.35** (AP50 45.85, mt5 35.05, mt2 37.33) vs 3-way 26.52 -> KEEP, new full-test best. GLM cost $17.45.
  results/zs_mllm_glmv2_all_test.json, results/zs_five_q122_ml4v2_glmv2_all_test.json; card five_q122_ml4v2.md §13.
- Budget after this: paid API $87.78 total since 11-19 (B round 2 ~ $84.6 of its $120); Claude round 2 $6.05.
- With Sonnet boxes, GLM does not help (dev50 five:5 + Sonnet v2:5 + ML4:1 + GLM:1 = 41.97 vs 42.45 without) -> not run on mt5.

## 2026-11-21 round-2 summary (B)
KEPT: prompt v2 (JSON class names), ML4 `--effort low`, `--lenient` parse; multi-MLLM WBF. Full-test best
`five`+Qwen122+ML4 v2+GLM v2 = 27.35 (was 24.14); mt5 best `five`+Sonnet v2+ML4 v2 = 37.24 (was 35.88).
DROPPED: tiling (+0.35 mt5), set-verifier (ML4 +1.2 dev50, no stacking with strong boxes; ML4 default effort fails),
guided re-scoring (test -1.25), yx box reading. Spend: paid ~$84.6, Claude $6.05, GPU 0, codex 0. Nothing running.
