# Teacher matrix evaluation — result (2026-12-08)

Task `kokomi-teacher-matrix-eval`, five models, two prompt styles, 18 held-out gates
each (6 continuity, 6 direct identity, 6 tool routing). Kaggle Benchmarks free quota:
**$0.67 used** of $10 daily / $100 monthly. Evaluation only — no training data
harvested.

| Model | persona | persona + few-shot |
|---|---:|---:|
| gemini-4-neon | 15/18 (0.833) | 15/18 (0.833) |
| gemini-4-hydrogen | 15/18 (0.833) | 14/18 (0.778) |
| gemini-4-argon | 15/18 (0.833) | 13/18 (0.722) |
| gemini-3.8-flash | 13/18 (0.722) | 14/18 (0.778) |
| gemini-3.5-flash-lite | 13/18 (0.722) | 14/18 (0.778) |

Few-shot helps the cheap Flash models; it hurts Argon and Hydrogen. Neon is tied at
the top and insensitive to the style change. Input tokens were similar across models
(~5–6k), but output tokens varied widely (784 for flash-lite, 16k for Hydrogen),
which matters because output is billed higher.

## Implication for distillation

- The free-tier **Hydrogen** is as good as Neon on this small gate set without
  few-shot, so a paid teacher is not obviously necessary for tool/style behavior.
- Few-shot must be chosen per teacher; it is not universally better.
- All teachers still fail some gates, confirming that generated data must be filtered
  by our mechanical gates before training.
- See `docs/distillation_research.md` for the full pipeline and cost analysis.
