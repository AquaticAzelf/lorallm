# Benchmark verdict — v6 (2026-12-08)

v6 Kaggle run: `ok: true`, 1,538 steps, loss 1.60 -> 1.07, all 10 checks true.
Gate-selected checkpoint: `checkpoint-1400` (gate score 9/10). Benchmarked on the
same 140 eval cases + 120 identity probe. Raw: `docs/benchmark_v6_adapter.json`.

## Corrected metrics

| Metric | v3 | v5 | v6 | Gate |
|---|---:|---:|---:|---:|
| direct identity | 0.875 | 0.708 | **0.833** | >=0.85 — fail |
| continuity | 0.958 | 0.542 | **0.333** | >=0.90 — fail |
| correction | 0.417 | 0.458 | 0.250 | — |
| casual / technical | 1.000 | 1.000 | 1.000 | — |
| persona probe overall | **0.850** | 0.742 | 0.683 | — |
| tool_valid | 0.611 | 0.750 | **0.444** | >=0.90 — fail |
| stop_ok | 0.893 | 0.921 | **0.814** | >=0.95 — fail |
| false-denial recovery | 0.400 | 0.800 | 0.600 | — |

**v6 is not shippable.** It is worse than v5 on tools, stop, continuity, and
overall persona, and worse than v3 on everything except raw identity.

## What went wrong (from actual outputs)

1. **The conversational rows taught clarification, not acknowledgment.** prompts
   like "Remember this" now produce "What do you need?", "What should I remember?",
   "What did you need?" — because the new answer bank included tails like "Tell me
   what you need" and "Tell me more when you're ready." The model latched onto the
   question form. This is why continuity fell to 0.333, below even v5's 0.542.
2. **Fake multi-turn hallucinations appeared** — answers containing embedded
   `user` / `assistant` turns with unrelated Q&A (capitals, time). Stop_ok fell.
3. **Cutting canonical tool rows 2,600 -> 1,800 broke tool envelopes.** tool_valid
   fell 0.750 -> 0.444. v5's diversity was the thing holding tool quality up.
4. Direct identity improved over v5 (0.708 -> 0.833) from the v3 verbatim rows,
   but that alone is not enough.

## Recommended v7 (one variable set)

Keep all of v5's data **unchanged**, and make only these changes:

1. Restore v5's tool slice exactly (canonical 2,600, no_tool 100) — v5 was the
   best tool version; do not cut it again.
2. Keep v3's direct/continuity rows verbatim (as v6 did).
3. Replace the 600 conversational rows with **pure acknowledgments only**:
   "I'll keep that in mind.", "I'll remember that.", "I'll note that for later.",
   "I'm here.", etc. No tails that ask questions, no "Tell me...", no tool JSON.
4. Add near-miss negative examples around "remember / note / save / list" prompts
   so the model learns the boundary between a text acknowledgment and a memory
   tool call.
5. Add a gate that rejects conversational answers containing "?" at all, and a
   gate that rejects embedded `user` / `assistant` turns, before submitting.

No merge, no GGUF. v7 needs a new Kaggle submission and explicit approval.
