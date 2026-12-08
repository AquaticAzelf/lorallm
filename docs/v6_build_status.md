# v6 build status — FAILED (2026-12-08)

**v6 is complete but not shippable.** It was submitted to Kaggle, the run completed
(`ok: true`, 1,538 steps), and the benchmark failed every gate. No merge, no GGUF.

- Run: `uxie2000/lorallm-v6-full-training-run` — COMPLETE, output downloaded to
  `.superpowers/kaggle-v6-output`.
- Full analysis: `docs/benchmark_v6_verdict.md`. Raw: `docs/benchmark_v6_adapter.json`.
- Gate-selected checkpoint: `checkpoint-1400` (10 held-out prompts / 64 tokens after
  the first 30-prompt selection timed out on the RTX 3050).
- Measured: direct 0.833, continuity 0.333, tool_valid 0.444, stop_ok 0.814,
  persona probe 0.683 — all below target.

## Why it failed

The 600 conversational rows included question-shaped answers, so ordinary prompts
like "Remember this" produced "What do you need?" instead of an acknowledgment.
Cutting canonical tool rows 2,600 → 1,800 also broke tool envelopes.

## What replaced it

v7 restores v5's tool slice exactly, keeps v3's direct/continuity rows verbatim, and
rebuilds the conversational rows as pure acknowledgments with coherence gates. See
`docs/v7_build_status.md`. This document is historical; do not treat it as current.
