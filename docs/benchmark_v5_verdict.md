# Benchmark verdict — v5 (2026-12-07)

v5 completed `ok: true` (1,526 steps, loss 1.74 → 1.18; all 10 run checks true).
Scored on the same 140 eval cases + 120 identity probe. Raw:
`docs/benchmark_v5_adapter.json`.

| Metric (corrected) | v2 | v3 | v4 | v5 |
|---|---:|---:|---:|---:|
| identity (strict = lenient) | 0.333 | 0.361 | 0.333 | 0.361 |
| tool_valid (envelope rate) | 0.694 | 0.611 | 0.167 | **0.750** |
| stop_ok (no fake turns) | 0.843 | 0.893 | 0.607 | **0.921** |
| false-denial recovery | 0.800 | 0.400 | 0.100 | **0.800** |
| probe overall | — | **0.850** | 0.742 | 0.742 |

Per-probe buckets:

| Bucket | v3 | v4 | v5 |
|---|---:|---:|---:|
| direct_identity | 0.875 | 0.833 | 0.708 |
| continuity | 0.958 | 0.750 | **0.542** |
| correction | 0.417 | 0.125 | 0.458 |
| casual / technical | 1.000 | 1.000 | 1.000 |

## What v5 fixed and what it broke

**Fixed:** tool envelopes 0.611 → 0.750 (best so far), stop 0.893 → 0.921
(best), false-denial recovery 0.400 → 0.800. The diversity fixes worked.

**Broke:** fresh-prompt persona probe 0.850 → 0.742. The continuity collapse
is **tool over-triggering**, not the diversity tails:
- "Remember this" → `{"tool":"memory_remember","arguments":{"query":"this"}}`
  (wrong argument name — the tool expects `fact`)
- "Save that thought" → `memory_recall` instead of a text acknowledgment
- "Put that on the list" → hallucinated `add_item` tool

v3 answered these in plain text ("I'll keep that in mind."). v5's much larger
canonical tool set made the model emit tool calls on ordinary conversational
prompts. Direct identity also fell 0.875 → 0.708.

## Verdict

**Neither v3 nor v5 is shippable.** v3 has the best persona behavior and weakest
tools; v5 has the best tools/stop and over-triggers tools in conversation.
No merge, no GGUF.

## Recommended v6 (one variable set)

Keep v5's tool-envelope diversity and stop behavior, but fix the over-triggering:

1. Add ~800–1,000 **no-tool conversational rows** using continuity/direct/casual
   prompts with plain-text acknowledgments, so "remember this" maps to text,
   not a tool call.
2. Cut canonical tool rows from 2,600 to ~1,800 and raise no_tool from 100 to
   ~400; keep ≥50 argument sets per tool and the per-tool envelope cap.
3. Restore v3's unmodified direct/continuity rows (no appended tails).
4. Keep correction 800 diverse assertions and factual_qa 500.
5. Select the final checkpoint by generation gates, not eval_loss.

Target: direct ≥0.85, continuity ≥0.90, tool_valid ≥0.90, stop_ok ≥0.95.
Requires a new Kaggle run and explicit approval.
