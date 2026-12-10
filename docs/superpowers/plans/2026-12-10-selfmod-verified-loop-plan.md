# Self-Modification Verified Loop — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Prove the self-improvement loop end-to-end locally: current best model generates candidate tool-call training rows on fresh verifiable prompts, only mechanically verified rows survive, ready to merge into the next training tier.

**Architecture:** `scripts/selfgen_pilot.py` builds programmatic tool prompts with known intended envelopes (all 10 tools), generates greedily from base+checkpoint-1750 in 4-bit via the patched `frontier_lite` loader, verifies each output (strict `validate_tool_call` schema + intended-tool/argument grounding + dedup vs held-out/train first prompts), and writes kept ChatML rows to `data/selfgen_v1.jsonl` with per-tool keep stats. Pure prompt/verifier logic is unit-tested without torch; generation is exercised by the pilot run itself.

**Tech Stack:** Python, scripts/frontier_lite.py loader (patched, Unsloth-first + lora_B guard), scripts/tool_schemas.py, scripts/validate_v8.py parse/normalize.

**Spec:** `docs/superpowers/specs/2026-12-10-beat-nanbeige-campaign.md` Tier 3 (self-improvement by rejection sampling); Tier 2 teacher loop is next (needs llama.cpp — no cmake/MSVC locally, prebuilt binary path).

## Global Constraints

- No paid services; local GPU work announced before running (user consented 2026-12-10).
- Training stays on Kaggle (peak 9.30GB > local 6GB); local GPU is inference-only.
- Held-out sets (eval/general/probe) are never trained on: zero first-prompt overlap required.
- Kept rows must pass strict schema validation — no partial envelopes.
- User delegated approach choice ("whatever is the best approach") — native execution, no review bounce.

## Review Focus

- Silent identity adapter (Dec 10 bug recurring): loader guard must fire; pilot asserts kept-row outputs differ from base-style prose by construction (JSON-only outputs).
- Loose verifier teaching wrong args: intended values checked token-wise; optional-looking args (limit/mode/objective) are stated in prompts and required for strict pass.
- Contamination: dedup against final_v9_4b train + all held-out first prompts before generation spend.
- Style drift: reject non-JSON preambles, >80-word outputs, embedded fake turns.
- Greedy-only diversity ceiling: pilot measures keep-rate per tool; sampling (k>1) is a follow-up, not v1.

---

### Task 1: Prompt families + verifier (pure, tested)

**Files:**
- Create: `scripts/selfgen_pilot.py`
- Test: `tests/test_selfgen_pilot.py`

**Interfaces:**
- Produces: `make_tool_prompts(seed: int = 7, per_tool: int = 24) -> list[dict]` with keys `prompt`, `tool`, `arguments`, `required` (subset of arguments checked token-wise)
- Produces: `verify_envelope(output: str, expected: dict) -> tuple[bool, str]` — (ok, reason)
- Produces: `build_row(prompt: str, output: str, tool: str) -> dict` — ChatML text + metadata

- [ ] **Step 1: Write failing tests** — deterministic prompt count/coverage (10 tools × per_tool, unique prompts); verifier accepts exact intended envelope, accepts token-reordered query, rejects wrong tool / bad JSON / wrong required arg / preamble / >80 words; build_row round-trips through `validate_v8.parse_messages` and `validate_tool_call`.
- [ ] **Step 2: Run tests, verify failure** (`pytest tests/test_selfgen_pilot.py` — ImportError expected)
- [ ] **Step 3: Implement** the three functions + topic/template tables; verifier uses `validate_tool_call` first, then tool equality, then per-required-key token-subset (strings) / equality (ints).
- [ ] **Step 4: Run tests, verify pass**
- [ ] **Step 5: Commit** with Task 2.

### Task 2: Generation + dedup runner

**Files:**
- Modify: `scripts/selfgen_pilot.py` (add `load_seen_prompts()`, `main()`)

**Interfaces:**
- Consumes: Task 1 functions; `frontier_lite.load_model_for_eval(base, adapter, 2048, load_in_4bit=True)`; `frontier_lite.generate_texts(model, tok, prompts, 64, batch_size=8, max_seq_len=2048)`
- Produces: CLI `python scripts/selfgen_pilot.py [--per-tool N] [--seed S] [--out PATH]` writing kept rows JSONL + printing per-tool keep stats and reject-reason counts. Defaults: adapter `.superpowers/kaggle-v9-4b-control-output/lorallm_full/trainer/checkpoint-1750`, base = local HF snapshot glob, out `data/selfgen_v1.jsonl`.

- [ ] **Step 1: Implement** dedup (normalize+parse first prompts of final_v9_4b train/eval/general/probe; skip collisions, count them) and the generation loop; render prompts as ChatML with empty think block matching training format.
- [ ] **Step 2: Syntax + unit tests still green** (`py_compile`, pytest Task 1 file)
- [ ] **Step 3: Commit** `feat(selfgen): verified self-generation pilot (tool envelopes)`

### Task 3: Pilot run + record

**Files:**
- Created by run: `data/selfgen_v1.jsonl` (gitignored)
- Modify: `docs/v9_4b_build_status.md`, `docs/handoff_2026-12-10.md`

- [ ] **Step 1: Announce GPU use, run pilot** with train-venv python: `scripts/selfgen_pilot.py --per-tool 24` (240 prompts, expect kept rows < prompts; record per-tool keep rates verbatim).
- [ ] **Step 2: Sanity-check output file** — every row parses, envelopes validate, zero held-out overlap (script asserts; re-check counts with a quick read).
- [ ] **Step 3: Record results** in build status + handoff next-steps (pilot stats, llama.cpp prebuilt as teacher-loop next step, restage note for Kaggle frontier rerun unchanged).
- [ ] **Step 4: Commit + push** docs.
