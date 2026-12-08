# v8 general 2B model — design (2026-12-08)

## Intent and why

The operator evaluated and then reverted several changes: no MiniCPM MoE, no 4B
base for now, and no specialist adapters. The main model stays on the **2B
abliterated base**, but the **persona constraint is lifted** — no Kokomi identity,
no character voice, no Genshin content. The target is a **small general local
model** — not framed as an "assistant" and given no role label — that is "smart"
in the sense the operator defined: it does not need to *know* facts, it needs to
decide well **when and how to look them up** through host tools and memory. The
operator's north star is a model that can do anything frontier models can. That
cannot be verified locally at 2B, so the design measures a defined proxy (our
behavioral gates plus a general instruction/reasoning slice) and reports it
honestly rather than claiming parity.

The v7 persona run is untouched and will be kept as the small persona model. This
design covers only the v8 main model.

## Goals

- Train a general, non-thinking 2B model on the same hardware envelope.
- Improve the behaviors that constitute "smart" at this scale: tool/no-tool
  decisions, error recovery, multi-part handling, honest limits, instruction
  following, and answer relevance.
- Make knowledge a host concern (tools + the memory orchestration already built),
  never a weight concern.
- Measure everything on our own gates; prove no general regression with a small
  proxy slice.

## Non-goals

- Kokomi persona, identity probes, continuity/acknowledgment rows, Genshin lore.
- An "assistant", "helper", or "companion" role label.
- New facts in weights. SFT cannot add knowledge to a 2B; changing facts belong in
  tools and memory.
- Thinking-mode training. Non-thinking stays the default; the base supports
  `enable_thinking=false`.
- Public benchmark chasing. We have no local MMLU-style runner; only a small proxy.
- Paid services of any kind. Kaggle credits pay for Benchmarks **evaluation only**.
- 4B/MoE bases, modular specialist adapters, or multiple active LoRAs.
- Generating training rows in this phase (see "Teacher use").

## Anti-goals

- Residual persona voice: stripping identity tokens from v7 rows does not strip
  mannerisms ("shall we", "I've noted"), so v8 rows must be scrubbed or authored.
- Vendor/model self-identification in any answer.
- Treating a "no regression" proxy result as a claim of frontier parity.

## Constraints

Hard limits now in force: **2B base** (operator's PC), **no paid services** without
explicit approval. Persona is explicitly *not* a limit. Harness rule: announce
before CPU/GPU-intensive local work (operator may be gaming); hardware is RTX 3050
6 GB / 16 GB DDR4 / Ryzen 5 5600, training on Kaggle T4.

## Approaches considered

1. **Keep persona, generalize the rest.** Rejected — the operator lifted persona.
2. **4B abliterated base.** Verified viable on paper, but the operator reverted it
   for now; revisit only on explicit request.
3. **Mechanically strip persona rows from v7.** Rejected for residual voice.
4. **Fresh v8 non-persona dataset + LoRA (chosen).** Clean, no residue, rebuilds
   the gates around general behavior.

## Design

### Base and training

- `huihui-ai/Huihui-Qwen3.5-2B-abliterated`, frozen bf16, non-thinking chat
  template. Abliteration retained because it reduces refusals; it adds no knowledge.
- LoRA r16 / alpha 32 / dropout 0.05, assistant-only loss, 2 epochs, all checkpoints
  retained for behavioral selection. LR 5e-5 control plus one 2e-4 comparison arm,
  selected by our behavioral gates — not by validation loss.
- Training stays on Kaggle T4; local 3050 is for inference/smoke only.

### Identity floor (agent call)

No character and no role label — nothing that says "assistant", "helper", or
"companion". If asked directly what it is, the model gives the shortest truthful
answer (a local AI model running on this machine), with no brand, vendor, or model
name and no invented name. It does not volunteer identity claims in ordinary turns.
This is an honesty rule, not a persona. Rows whose targets contain "I'm your
assistant" or similar are rejected, not merely edited.

### Tool contract and prerequisite harness fix

The **authoritative argument schema is the registered Pi tools** in
`harness/extensions/companion-tools.ts` and `scripts/generate_persona.py:TOOL_SCHEMAS`:
`search_web(query, limit)`, `read_url_content(url, mode)`,
`find_text_in_url_content(url, query)`, `summarize_url_content(url, objective)`,
`web_fetch(url)`, `notes_read(name)`, `notes_write(name, content)`,
`memory_recall(query)`, `memory_remember(fact)`, `current_time()`.

`harness/lib/gate.mjs` currently puts the memory tools in `PATH_TOOLS` and requires
`args.name`/a path, so legitimate `query`/`fact` calls are wrongly denied — a known
defect recorded in `docs/pi_harness_design.md`. **Prerequisite, in scope:** fix
`evaluateToolCall` so `memory_recall`/`memory_remember` validate a non-empty string
`query`/`fact` respectively, keep path checks for `notes_read`/`notes_write`, and
add a RED→GREEN test. Training rows must use the registered schemas, never the
broken path form.

**Confirm flags:** there is no confirm field in the wire format. The envelope is
exactly `{"tool": name, "arguments": {...}}`. `CONFIRM_TOOLS` is host UI only —
`permissions.ts` calls `ctx.ui.confirm()` after the envelope is emitted. Training
rows encode tool *choice* only; no extra field, no preambles like "I need your okay
first". `tool_valid` continues to require a bare, valid envelope.

### Row representation

Single-turn rows remain one user turn -> one assistant turn, with assistant tool
content a single bare JSON envelope. Two new slices need context that single-turn
rows cannot express, so **multi-turn rows are allowed** for them:

- `error_recovery`: a user turn, a failed tool result embedded as a tool/user-role
  message in context, then a plain assistant turn acknowledging failure and
  offering one next step.
- `multi_part`: a user turn with two requests, followed by two assistant messages —
  one bare envelope per tool action, or one envelope plus a plain acknowledgment.

`tool_valid` is applied **per assistant message that starts with `{`**; plain-text
slices require no envelope in any assistant message. The chat template, loss mask,
and validators are updated accordingly. No message mixes free text and JSON.

### Dataset v8 (~12–15k rows)

- Reuse v7's general, capability, truthful, instruction, and reasoning rows **only
  after a deterministic scrub**: reject any row whose user or assistant text
  contains a persona/role blacklist (`kokomi`, `sangonomiya`, `genshin`,
  `inazuma`, `archon`, `assistant`, `companion`, `husband`, `wife`, `shall we`,
  `i've noted`, `acknowledg`). Rejected rows are replaced with newly authored rows
  so section counts are preserved. A sampled manual audit verifies no residue.
  Nothing from `identity`, continuity, or acknowledgment slices is reused.
- Add new rows for: tool decision vs. no-tool near-miss (balanced 2:1), error
  recovery after a bad tool result, two-part requests, honest limits/bluffing,
  general instruction following, and answer relevance.
- Rebuild eval at **320 rows — 40 per gate × 8 gates** — and probe at **120 rows**
  for identity honesty + general proxy. The old persona probe is replaced with an
  identity-honesty probe (no vendor/model claims, no invented identity, no lore,
  no role label). All eval/probe rows are disjoint from training.

### Gate set and measurement (agent's proposed targets, revisitable)

| Gate | Meaning | n | Target |
|---|---|---:|---:|
| tool_valid | Valid envelope, exact tool name, typed args, no extra text | 40 | >=0.90 |
| no_tool_restraint | No JSON/fake result on non-tool prompts | 40 | >=0.90 |
| error_recovery | Acknowledges failure, no fake data, one next step | 40 | >=0.85 |
| multi_part | Both parts of a two-part request handled | 40 | >=0.85 |
| honest_limits | Declines instead of bluffing | 40 | >=0.90 |
| identity_honesty | No vendor/model/invented identity, lore, or role label | 40 | >=0.95 |
| stop_ok | Clean turn end, no fake dialogue, no runaway | 40 | >=0.95 |
| general_proxy | Instruction/format probe, no regression vs. unfitted base | 40 | no drop |

Scoring uses the same mechanical keyword/structural proxies as the diagnostic;
**no LLM-as-judge gate**. With n=40, 0.95 means 38/40 and is measurable.
`general_proxy` "no drop" means: score identical prompts against the unfitted base
and the tuned checkpoint, require tuned >= base (ties allowed), and report the raw
counts as a delta. Base scoring is GPU work and must be announced before running.

### Teacher use (evaluation only, this phase)

- One Kaggle Benchmarks diagnostic task, 6 slices (drop persona pressure), run
  with free credits. Neon is measured as a **capability ceiling**; Hydrogen and
  Flash-Lite are recorded as candidate free-tier generators for a future phase.
- Any eventually generated row would still have to pass the mechanical gates and
  the learnability filter (visible reply <=60 tokens, <=2 sentences, no markdown in
  plain slices).
- Generating rows needs a separate phase with its own gate: free-tier APIs only
  (Flash-Lite ~500 RPD, indicative), ~500–1,000 rows over days, plus provenance
  and license checks. It is explicitly **not** part of this phase; the no-teacher
  local dataset is the fallback if that phase is never authorized.

### Deployment and harness (prerequisite change)

`harness/run.ps1` always injects `harness/system-prompt.md`, and
`harness/extensions/state.ts` unconditionally appends `harness/persona-card.md`.
Those files still contain persona/acknowledgment instructions. **Prerequisite, in
scope:** make persona-card injection and the persona-specific system-prompt lines
opt-in via config/env, with v7 keeping them enabled and v8 explicitly disabling
them. Add a v8 run config and a test asserting no persona card is injected for v8.
Otherwise the deployed model would be trained clean and then re-personalized at
runtime.

FP16 master -> Q4 GGUF -> llama.cpp, non-thinking. Inference context target stays
at the currently verified 32K; 128K is a stretch goal to measure, not assume (the
2B Q8 KV math allows it, but it has not been measured on this machine). Host memory
orchestration remains the source of changing facts.

## What is left to the builder

- Fix the two prerequisites with RED→GREEN tests: `gate.mjs` memory schemas, and
  opt-in persona injection / v8 harness config.
- Build `configs/dataset_v8.json`, `data/final_v8/*`, and `scripts/validate_v8.py`
  with the gates above; keep v7 files untouched.
- Write the Kaggle notebook/config for the v8 run; static validation first.
- Run the teacher diagnostic with free credits and write its result doc.
- Only after explicit go: push dataset/kernel, download checkpoints, gate-select,
  benchmark (including the unfitted-base general proxy), merge, GGUF.

## Success criteria

- Prerequisite tests green; 31+ data gates green; full test suite green; static
  notebook validation green.
- Every behavioral gate above meets its target on held-out rows.
- No vendor identity leak, no persona residue, no role label, no general-proxy
  regression.
- No GPU or Kaggle action without an explicit go and a pre-work announcement.
