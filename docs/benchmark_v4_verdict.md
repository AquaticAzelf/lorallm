# Benchmark verdict — v4 (2026-12-06)

v4 Kaggle run completed `ok: true` (1,838 steps, loss 1.66 → 1.03), but the
adapter is **worse than v3 on every gate**. Raw: `docs/benchmark_v4_adapter.json`.

| Metric | v2 | v3 | v4 |
|---|---:|---:|---:|
| identity (strict = lenient) | 0.333 | 0.361 | **0.333** |
| intrusion | 0.000 | 0.000 | 0.000 |
| tool_valid (envelope rate) | 0.694 | 0.611 | **0.167** |
| false-denial recovery | 0.800 | 0.400 | **0.100** |
| stop_ok (no fake turns) | 0.843 | 0.893 | **0.607** |
| identity probe overall | — | 0.850 | **0.742** |

## Root cause

1. **Canonical tool rows were too repetitive on the assistant side.** 250 rows
   per tool shared nearly identical JSON envelopes, so the model memorised a
   degenerate form: nested `{"arguments": {"tool": ...}, "tool": "tool_call"}`,
   invented names (`current_date`, `tool_call`), and wrong tool choice.
   Diversity must be in **arguments and phrasing on both sides**, not just the user turn.
2. **Correction prefix variants overfit.** "Actually / Wait — / No," over the same
   ~55 assertions made correction answers worse, not better.
3. **Fake turns got much worse** (stop_ok 0.607): the single-turn new slices did
   not offset the multi-turn general replay, and the repeated envelopes made
   continuation more likely.

## Decision

**Do not merge v4. v3 remains the best adapter so far** (identity 0.361, tool 0.611,
stop 0.893, probe 0.850) — still below the gates, but clearly the strongest.

## Next

1. Screen all five downloaded v4 checkpoints on a representative subset using
   generation gates, not eval_loss — loss-based selection may have discarded a
   much better checkpoint.
2. If none clears the gates, v5 data must fix the actual cause: diverse assistant
   tool envelopes, genuine new correction scenarios (not prefix variants), and
   multi-turn general replay removed or converted to single-turn.
