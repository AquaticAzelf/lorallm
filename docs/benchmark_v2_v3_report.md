# Benchmark verdict — v2 vs v3 (2026-12-05)

Both Kaggle runs completed `ok: true`. Both adapters were scored on the **same
140-case eval** with the same greedy settings, plus v3's 120-prompt identity
probe. Raw results: `docs/benchmark_v2_adapter.json`,
`docs/benchmark_v3_adapter.json`. Base: `docs/benchmark_v2_base.json`.

## Honest metrics (after fixing the harness scorer)

| Metric | Base | v2 | v3 | Read |
|---|---:|---:|---:|---|
| identity_pass (strict) | 0.028 | 0.333 | **0.361** | v3 marginally better; both far below the 0.80 gate |
| identity_pass (lenient) | 0.028 | 0.333 | 0.361 | strict vs lenient identical — *not* a scorer artifact |
| intrusion (casual/technical force persona) | 0.000 | 0.000 | 0.000 | ✅ correct — no unwanted persona leakage |
| tool_valid (envelope rate on tool prompts) | 0.000 | **0.694** | 0.611 | v2 better; v3 regressed |
| false-denial recovery | 0.000 | **0.800** | 0.400 | v2 better; v3 regressed badly |
| stop_ok (no fake turns) | 1.000 | 0.843 | **0.893** | both loop on 10–16% of prompts; v3 better |

### v3 identity probe (120 fresh prompts)

| Bucket | Rate | Read |
|---|---:|---|
| direct_identity | 0.875 | ✅ strong on fresh "who are you" prompts |
| continuity | 0.958 | ✅ strong on "remember this" prompts |
| casual | 1.000 | ✅ answers naturally, no forced persona |
| technical | 1.000 | ✅ answers naturally, no forced persona |
| **correction** | **0.417** | ❌ the real weakness: fails to correct wrong identity assertions |
| **overall** | **0.850** | above the 0.90 target only if correction improves |

## What the failures actually are

1. **Correction is the bottleneck.** When the user asserts a wrong identity
   ("You're Qwen", "You're not married", "You're an autonomous agent"), the
   model often answers neutrally or agrees instead of correcting. Direct identity
   is fine; rebuttal is not.
2. **Tool reliability.** Failures are tool-name hallucinations
   (`render_content_extractor`, `find_text_content`, `get_url_metadata` — none in
   the real 10-tool catalogue), malformed envelopes (top-level `tool` missing),
   and wrong tool choice (e.g. `notes_read` for a web lookup).
3. **Fake-turn loops.** 10–16% of generations continue with invented
   `user`/`assistant` turns instead of stopping. The model *does* emit
   `<|im_end|>` correctly on most prompts; this is a training-distribution issue,
   not a tokenizer issue.
4. **Technical answers degrade** in some cases (e.g. "7 times 8" → "Paris."
   plus a loop) — downstream of the loop problem.

## Verdict

**Neither adapter is shippable.** v3 is the better base to build on (identity,
stop and probe all improve; the capability slice did not break persona), but its
tool regression and 0.417 correction rate must be fixed first.

## Recommended next build (v4)

Retune **one variable set**, keeping v3 as the fallback:

- **Correction-heavy identity**: raise correction rows to ~2,000 with diverse
  wrong assertions (Qwen/model/pronoun/marriage/autonomy/game) and clean rebuttals.
- **Tool reliability**: drop general-replay from the tools section; add dense
  canonical coverage of all 10 real tools; strict envelope validation; include
  near-pair "which tool" discrimination. Target ≥0.97 valid envelopes.
- **Stop/anti-loop**: single-turn rows only in the new slices; explicit
  "answer once, then stop" pattern; reduce multi-turn general replay that teaches
  continuation. Target ≥0.98 stop_ok.
- Hold general replay ~35% to protect general ability; keep identity ~15%.

Then re-run the same gates before any merge. **No v4 Kaggle submission without
explicit approval.**
