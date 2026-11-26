# Pipeline cards (RF100-VL, zero-shot)

One card per pipeline, template `_TEMPLATE.md`. Mini-test numbers are only comparable with each
other (see ../BRIEF_2026-11-19.md). Table filled in as cards are written.

| Card | Pipeline | Kind | full test mAP | mt5 mAP | mt2 mAP | Status |
|---|---|---|---:|---:|---:|---|
| (reference) | SAM 3 raw | detector | 15.37 | 20.19 | | done |
| (reference) | `five` (WBF of 5 detector sources) | detector fusion | 21.56 | 27.91 | | done |
| [sam3](sam3.md) | SAM 3 raw names | detector | 15.37 | 20.19 | 23.51 | full test done (A) |
| [mmgdino_l](mmgdino_l.md) | MM-GDINO-L raw names | detector | 15.86 | 22.82 | 25.99 | full test done (A) |
| [mmgdino_b](mmgdino_b.md) | MM-GDINO-B raw names | detector | 13.51 | 19.31 | 23.21 | full test done (A) |
| [sam3_mx](sam3_mx.md) | SAM 3 + Mistral-expanded names, self-WBF | detector + LLM names | 18.70 | 24.56 | 28.51 | full test done (A) |
| [eff3](eff3.md) | `eff3` WBF SAM 3 + sam3_mx + MM-GDINO-B | detector fusion | 20.07 | 26.62 | 29.88 | full test done (A) |
| [five](five.md) | `five` WBF of 5 detector sources | detector fusion | 21.56 | 27.91 | 31.30 | full test done (A) |
| [five_q122_ml4v2](five_q122_ml4v2.md) | WBF `five` + Qwen3.5-122B boxes + Mistral L4 boxes (prompt v2, low effort) | detector + 2 MLLMs fusion | **26.52** | 34.23 | 36.92 | full test done (B, 2026-11-21) |
| (in [five_q122_ml4v2](five_q122_ml4v2.md) §9) | WBF `five` + Sonnet 5.5 v2 + Mistral L4 v2 | detector + 2 MLLMs fusion | – | **37.24** | | mt5 done (B) |
| [five_q122_ml4v2 §13](five_q122_ml4v2.md) | WBF `five` + Qwen122 + Mistral L4 v2 + GLM 5.3f v2 (4 sources) | detector + 3 MLLMs fusion | **27.35** | 35.05 | 37.33 | full test done (B, 2026-11-21) |
