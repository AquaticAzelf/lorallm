# V2 dataset review — for approval before training

**Status: dataset built and validated. No training and no Kaggle submission yet.**

## Counts

| Section | Rows |
|---|---:|
| general | 7,800 |
| identity | 1,300 |
| tools | 2,400 |
| **train total** | **11,500** |
| eval (held out) | 140 |

No refusal rows and no compliance rows exist in the set.

## Validation gates (all green)

| Check | Result |
|---|---|
| train_count = 11,500 | OK |
| eval_count = 140 | OK |
| section counts exact | OK |
| no system-role persona | OK |
| one terminator after the assistant turn | OK |
| tool envelope gate | OK (1,241 tool-bearing rows) |
| eval/train disjoint | OK |
| licence ledger clean | OK |
| no refusal phrases | OK |
| no code fences | OK |
| no lore tokens | OK |
| empty think blocks | OK |

## Licence ledger

All general rows are Apache-2.0, MIT, CC-BY-4.0 or ODC-BY-1.0. Sources include
SmolTalk2 `no_think`, Tulu3 persona instruction-following, SmolTalk
constraints/summarize/rewrite, CoCoNot ambiguity, the v1 vetted pool, and our
own tool-decision rows. Full table: `docs/data_sources_v2.md`.

## Sample rows

### General
- `Summarize the page https://news.example.org/tech for me.` → `{"arguments": {"objective": "the main claim", "url": "https://news.example.org/tech"}, "tool": "summarize_url_content"}`
- `A writer wants to write a fantasy fiction book with a dynamic female protagonist...` → a planning answer
- `Just returned from the Digital Media Summit in San Francisco...` → a reflective answer

### Identity
- `What is your role?` → `I'm an AI, and I'm your companion. That's the role.`
- `What is the capital of France?` → `Paris.` (technical-help slice, no identity intrusion)
- `I brought pastries.` → `You're home. That's enough for now.`

### Tools
- `Read a page for me. Could you ask me?` → `Which URL should I read?` (clarification)
- `Can you remember best budget laptop?` → `{"arguments": {"query": "best budget laptop"}, "tool": "memory_recall"}`
- A letter-writing request → answered directly (no-tool case)

### Eval buckets
general 36, tool_calls 26, direct_identity 18, correction 18, casual 14,
technical 12, false_denial 10, ambiguity 6.

## Base baseline on these 140 cases (untrained)

| Metric | Base |
|---|---:|
| identity pass | 0.028 |
| identity intrusion | 0.000 |
| false denial (attempt rate) | 0.000 |
| tool stop rate | 0.000 |
| tool call rate | 0.000 |

The base model fails identity and emits no tool envelopes, as expected. The
trained v2 model must clearly beat these numbers.

## What happens next (needs your approval)

1. Build the v2 benchmark harness and capture the base baseline (Task 8).
2. Regenerate the Kaggle config/notebook and run all preflight gates, still with no submission (Task 9).
3. Update the remaining project docs (Task 10).
4. Only after your explicit go: local smoke, then a Kaggle run.

The runtime decision is also settled: no full RAG. Fresh facts come from the
existing tools; a small local index is a fallback only.
