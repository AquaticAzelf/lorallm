# Host memory orchestration — status (2026-12-08)

**IMPLEMENTED.** Training-free memory support for the Pi harness.

- `harness/lib/memory-router.mjs` — rules-first intent routing (8 tags, `none` default).
- `harness/lib/memory-compiler.mjs` — tiered evidence compilation with a 1,200-token
  hard budget, pinned facts never truncated, chat-control tokens neutralized.
- `harness/lib/memory-validator.mjs` — deterministic checks, reserved for later stages.
- `harness/extensions/memory.ts` — injects `## Relevant memory` on
  `before_agent_start`; bootstraps `profile.json`; logs `memory_route` entries.
- Wired in `harness/run.ps1`, documented in `harness/README.md`.

Verification: `node --test harness/tests/*.test.mjs` — 68 passed (before the later
v7 work; rerun before final sign-off if anything in harness changes). No GPU, no model
calls, no Kaggle changes. Spec and plan: `docs/superpowers/specs|plans/2026-12-08-host-memory-orchestration*`.

Deferred: model-backed routing fallback, grounding validator, escalation loop,
compaction ledger, and live measurement with a real GGUF (announce before GPU work).
