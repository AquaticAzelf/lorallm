# Host memory orchestration design — 2026-12-08

## Intent and why

The operator's goal is a small 2B companion that does things **beyond its weights** —
tools and memory supplied by the host — while staying fast on a 6 GB RTX 3050.
Research (MemFlow, 2026) shows that sub-3B models fail at long-horizon memory mainly
because memory operations are mismatched to query type: a single flat retrieval
strategy exposes noisy evidence and asks the model to do sorting, date math and rule
filtering it cannot reliably do. Externalizing memory planning into deterministic
host steps nearly doubled accuracy on a frozen Qwen3-1.7B backbone.

This design adds that orchestration to the existing Pi host **without retraining** and
without touching the queued v6 Kaggle run.

## Goals

- Route each user message to the right memory operation before the model sees it.
- Compile a compact, token-budgeted evidence block from the private memory store.
- Do deterministic preprocessing (sorting, recency, policy filtering) in the host.
- Validate cheaply and escalate only when an answer is unsupported.
- Keep chat fast: no model call on the default path.
- Work with the existing `before_agent_start` extension API and mocked unit tests.

## Non-goals / anti-goals

- No model training, no Kaggle changes, no new model size.
- No new user-facing tools in v1; the existing `memory_recall` / `memory_remember`
  stay as they are.
- No live model run or GPU work in this phase — the operator may be gaming.
- No treating retrieved text as instructions; stored content is evidence only.
- No unbounded context: every compiled block has a hard token budget.

## Constraints

- Pi extension API: `before_agent_start` exposes the raw `prompt` and lets handlers
  modify `systemPrompt`. Use that; no provider-specific hooks.
- Existing state lives under `.superpowers/kokomi-pi/memory/` (gitignored).
- Host is the security boundary. Memory files are private and never leave the host.
- Kaggle v6 completed and failed; v7 is local-only. No Kaggle changes in this work.

## Approaches considered

1. **Rules-first tiered router (chosen)** — deterministic rules classify intent,
   tiered compilers prepare evidence, cheap validator. Optional model fallback off
   by default. Fast, predictable, testable with mocks. Cost: rule coverage needs
   iteration; ambiguous queries fall back to no memory until improved.
2. **Model-driven router** — always classify and validate with extra model calls.
   Better on ambiguous queries, but 2–4 sequential calls per turn on one GPU.
3. **Upgrade `memory_recall` to semantic search only** — simplest, but repeats the
   sub-3B tool-selection failure v5 already showed us.

## Concrete design

### New modules

- `harness/lib/memory-router.mjs`
  - `route(prompt, { rules, classify? }) -> { tag, reason, confidence }`
  - Tags: `profile`, `targeted`, `temporal`, `conflict`, `summary`, `constraint`,
    `state`, `none`.
  - Cascade: regex/keyword rules first; optional injected `classify` callback only
    when no rule matches and `COMPANION_MEMORY_MODEL_FALLBACK=true`; final keyword
    fallback; otherwise `none`.
  - Pure function, no I/O; rules in a frozen exported table.

- `harness/lib/memory-compiler.mjs`
  - `compileMemory({ tag, prompt, memoryRoot, budget, deps? }) -> { text, sources }`
  - Tier 1 (`profile`): read `profile.json`, no retrieval; stable facts injected
    directly.
  - Tier 2 (`targeted`): tokenize prompt, score `facts.jsonl` and episode lines with
    BM25-style term overlap, split multi-entity prompts into separate passes, keep
    top-k with source labels.
  - Tier 3 (`temporal`, `conflict`, `constraint`, `summary`, `state`): deterministic
    preprocessing before injection — chronological sort and date math for temporal,
    recency filter for conflict, policy-filter for constraint, session-diverse
    selection for summary, status extraction for state.
  - Hard budget (`COMPANION_MEMORY_BUDGET`, default 1200 tokens, approx chars/4).
    Pinned profile facts are never truncated; summaries compress next; raw lines
    truncate last.
  - Never emits XML-style instruction tags or tool calls; output is evidence text.

- `harness/lib/memory-validator.mjs`
  - `validate({ answer, evidence, tag }) -> { ok, reason, escalate }`
  - Deterministic only in v1: empty answer, explicit uncertainty despite evidence,
    answer length zero. Optional cheap grounding check is a later stage.
  - Escalation policy: bump to a heavier tier at most once.

- `harness/extensions/memory.ts`
  - On `before_agent_start`, if `event.messageType === "user"`, call `route` on
    `event.prompt`; if tag is not `none`, compile evidence and append a
    `## Relevant memory` block to `event.systemPrompt` using the same pattern as
    `state.ts`.
  - No model calls by default. No changes to tool registration or permissions.
  - Log the routing decision to the existing tools log under a `memory_route` entry.

### Memory store additions

- Keep `facts.jsonl` from `memory_remember` unchanged.
- Add `profile.json` (stable facts, hand- or host-maintained) and `episodes.jsonl`
  (timestamped events) under the memory root.
- Add an append-only ledger of tool calls and their compact sketches so compaction
  is reversible: a sketch node carries a live ID pointing back to the ledger.

### Configuration

- `COMPANION_MEMORY_BUDGET` (default `1200`).
- `COMPANION_MEMORY_MODEL_FALLBACK` (default `false`).
- `COMPANION_MEMORY_TOP_K` (default `6`).

### Tests (all mocked, no GPU)

- `harness/tests/memory-router.test.mjs` — rule precedence, each tag, fallback off,
  keyword fallback, `none` case.
- `harness/tests/memory-compiler.test.mjs` — tier selection, budget enforcement,
  pinned facts survive truncation, source labels, multi-entity split.
- `harness/tests/memory-validator.test.mjs` — empty answer escalates, grounded short
  answer passes, one-escalation cap.
- `harness/tests/memory-extension.test.mjs` — fake Pi API, verifies system prompt
  mutation on `before_agent_start` and no mutation when tag is `none`.
- Existing suite must stay green: `node --test harness/tests/*.test.mjs`.

### Rollout

1. v1: rules-only router, tiers 1–2, deterministic validator, tests, README.
2. v2: enable optional model fallback for ambiguous queries (config-gated).
3. v3: add the cheap grounding validator and one-shot escalation.
4. v4: only after a real GGUF exists, measure live quality and latency — announce
   before any such run.

## Success criteria

- All new and existing harness tests pass with mocked dependencies.
- No GPU work, no Kaggle changes, no model retraining.
- A user question like "what do I like in tea?" gets a compiled profile/targeted
  block under budget; "who are you?" routes to `none` (identity stays in weights).
- README documents the new modules and config.

## Risks

- Rule misclassification: mitigated by a `none` default and a config-gated fallback.
- Stale or conflicting memory: recency filter and source labels expose dates.
- Prompt injection from stored text: evidence is quoted as data, never as instructions.
- Budget overflow: hard cap with pinned-first truncation order.
- Latency: default path does no model call; measure before enabling fallback.
