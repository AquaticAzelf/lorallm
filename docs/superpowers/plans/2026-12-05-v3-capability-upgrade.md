# V3 Capability Upgrade Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans (native execution was chosen for this project).

**Goal:** Build a 14,000-row v3 dataset and a matching Kaggle run that improves short-form capability and instruction-following at 2B while preserving Kokomi identity, tool reliability, and stop behavior.

**Architecture:** A new `configs/dataset_v3.json` drives parameterized v3 builders. General/identity/tools are rebuilt from the existing v2 pools and generators at v3 counts; four new slices (reasoning, capability, instruction, truthful) come from public HF datasets plus authored templates. Training stays one 16-bit LoRA, merged to one FP16 master then one Q4 GGUF — no adapters.

**Tech Stack:** Python 3.14 venv (`C:\Users\Azelf\Documents\lorallm\.superpowers\venv`), `datasets` 5.2.0 streaming, Jinja2 template `scripts/qwen35_chat_template.jinja`, pytest, Kaggle CLI.

**Spec:** `docs/superpowers/specs/2026-12-04-v3-capability-upgrade-design.md`

## Global Constraints

- Base `huihui-ai/Huihui-Qwen3.5-2B-abliterated`, 2B only; no base switch.
- 16-bit LoRA r16/α32 on frozen weights; no QLoRA.
- Non-thinking; EOS `<|im_end|>`; left truncation; hard ceiling 8192 tokens.
- Persona baked into weights; single merged model; no opt-in persona/capability adapters.
- No refusal or compliance rows; filter denial phrasing from general data.
- Kokomi she/her, married to Azelf (he/him); no Genshin lore; identity facts only in assistant turns; never a system prompt.
- No full RAG; fresh facts come from host tools.
- Host is the security boundary; no paid services; no Kaggle submission without explicit approval.
- User reviews final data sections and sample rows before training.

## Resolved Design Ambiguities

- Capability composition in the spec sums to 1,200 while the bucket is 1,100. Resolved to **1,100**: natural_reasoning 400, WebInstruct-verified 250, SmolTalk2 science/math 250, Tulu3 IF 100, short-CoT math 100.
- Tulu3 feeds both capability and hard-IF. Resolved: 100 Tulu3 rows in capability; hard-IF takes a separate 900-row selection; global dedup by text.
- `facebook/natural_reasoning` is **CC-BY-NC-4.0**. Added to `allowed_licenses` with a `private_noncommercial_only` note and ledger entry; not redistributed.
- SmolTalk2's card has no explicit license; v2 already used Apache-2.0 for it. Keep Apache-2.0, flagged `card_unverified` in the ledger.
- v2's 140-case eval is reused as the primary held-out set. A separate 120-prompt identity probe is added for the v3 gate but is **not** trained on.

## Review Focus

- Capability rows that smuggle long chain-of-thought (>512 tokens) or code fences.
- Hard-IF rows whose answer violates the requested format/keyword constraint.
- Truthful rows that hallucinate instead of saying they need to check.
- Identity rows that drift to third person, mention lore, or put facts in a system turn.
- Tool rows with valid JSON but the wrong tool or arguments.

## File Structure

- Create `configs/dataset_v3.json` — counts, buckets, slices, seed, licenses.
- Create `scripts/dataset_v3_config.py` — load + sum/forbidden-section checks with v3 expectations.
- Create `scripts/fetch_capability_v3.py` — capability slice adapters and filters.
- Create `scripts/build_v3_slices.py` — reasoning, instruction, truthful slices.
- Create `scripts/build_eval_v3.py` — 120 identity probes (held out, separate file).
- Create `scripts/build_general_v3.py` — rebalance 4,900 from v2 curated.
- Modify `scripts/generate_identity_v2.py` → add `generate_identity_v3.py` (config-driven quotas).
- Modify `scripts/generate_tools_v2.py` → add `generate_tools_v3.py` (reads `tool_slices`).
- Create `scripts/assemble_v3.py`, `scripts/validate_v3.py`.
- Create `scripts/kaggle_run_v3.py`, `scripts/build_full_notebook_v3.py`, `notebooks/kaggle_full_v3.ipynb`.
- Create `configs/smoke_local_v3.json`, `tests/test_dataset_v3.py`.
- Modify `scripts/check_input_layout.py` (+`v3`), `scripts/validate_notebook.py` (+`v3`).

Interfaces (produced by each builder, consumed by `assemble_v3`):
- every chunk is JSONL of `{"text": str, "category": str, "slice"|"bucket": str, ...}` with `text` ending in `<|im_end|>`;
- general rows keep `bucket, source, license, source_row_id`.

---

### Task 1: v3 config and loader

**Files:** Create `configs/dataset_v3.json`, `scripts/dataset_v3_config.py`, `tests/test_dataset_v3.py`.

- [ ] Write `test_v3_config_counts` asserting the loader returns `train=14000` and each section sum matches.
- [ ] Run it; expect `ModuleNotFoundError`.
- [ ] Write the config with: general 4900 (buckets 1600/800/500/500/500/400/400/200), identity 1700 (420/420/450/280/130), tools 2900 (800/450/350/350/450/500), reasoning 1600, capability 1100, instruction 900, truthful 900; `eval: 140`; `seed: 20261205`; `allowed_licenses` extended with `CC-BY-NC-4.0`.
- [ ] Write `load_dataset_v3_config()` mirroring v2's loader (sum checks, forbidden sections).
- [ ] Run test; expect PASS. Commit.

### Task 2: general rebalance (4,900)

**Files:** Create `scripts/build_general_v3.py`; test in `tests/test_dataset_v3.py`.

- [ ] Test: output has exactly 4,900 rows, bucket counts match the v3 config, every row's `text` ends with `<|im_end|>`, licences are in the allowed set.
- [ ] Run; expect fail (file missing).
- [ ] Implement: read `data/general_v2/curated.jsonl`, group by `bucket`, take the configured count per bucket deterministically (sort by sha256 of text), pass rows through unchanged (text already rendered), write `data/general_v3/curated.jsonl`.
- [ ] Run; expect PASS. Commit.

### Task 3: identity 1,700

**Files:** Create `scripts/generate_identity_v3.py` (reuse v2 banks via import), test in `tests/test_dataset_v3.py`.

- [ ] Test: 1,700 rows, slice counts match, `category=="identity"`, no system role, no lore tokens.
- [ ] Run; expect fail.
- [ ] Implement: import the question/answer banks from `generate_identity_v2`, read quotas from the v3 config (including per-direct sub-quotas scaled to 420), render via `assemble.render_qwen35`, write `data/persona_v3/identity.jsonl`.
- [ ] Run; expect PASS. Commit.

### Task 4: tools 2,900

**Files:** Create `scripts/generate_tools_v3.py`, test in `tests/test_dataset_v3.py`.

- [ ] Test: 2,900 rows, slice counts match config, every tool row passes `validate_tool_row`, replay rows have `bucket/source/license`.
- [ ] Run; expect fail.
- [ ] Implement: copy `generate_tools_v2` logic, read `tool_slices` from config, expand near-pairs/arg-variants to 450/350, draw 500 replay rows from the unused general raw pool, dedup globally.
- [ ] Run; expect PASS. Commit.

### Task 5: capability slice (1,100)

**Files:** Create `scripts/fetch_capability_v3.py`, test in `tests/test_dataset_v3.py`.

- [ ] Test: 1,100 rows, source split 400/250/250/100/100, each `text` ≤512 estimated tokens, no code fences, ends with `<|im_end|>`, licence in allowed set.
- [ ] Run; expect fail.
- [ ] Implement streaming adapters: natural_reasoning (`question`+`reference_answer`), WebInstruct (`question`+`answer`), SmolTalk2 no_think science/math (messages, strip code), Tulu3 IF (`messages`), GSM8K short-CoT (de-calculator, keep final). Filter length, dedup by sha256, write `data/capability_v3/all.jsonl` + licence ledger.
- [ ] Run; expect PASS. Commit.

### Task 6: reasoning (1,600), instruction (900), truthful (900)

**Files:** Create `scripts/build_v3_slices.py`, test in `tests/test_dataset_v3.py`.

- [ ] Test: counts 1,600/900/900, reasoning rows have 2–4 step markers and no code fences, truthful rows contain an honest-check or direct-answer pattern, instruction rows keep their constraint text.
- [ ] Run; expect fail.
- [ ] Implement: reasoning = 900 GSM8K short-CoT + 700 SmolTalk2 science/math; instruction = 900 Tulu3 persona-IF rows filtered to ≤512 tokens; truthful = authored templates (300 uncertainty, 300 direct factual, 300 check-via-tool) rendered through the pinned template. Write `data/slices_v3/{reasoning,instruction,truthful}.jsonl`.
- [ ] Run; expect PASS. Commit.

### Task 7: eval and identity probes

**Files:** Create `scripts/build_eval_v3.py`, test in `tests/test_dataset_v3.py`.

- [ ] Test: `data/final_v3/eval.jsonl` has the 140 v2 cases and `data/final_v3/identity_probe.jsonl` has 120 prompts; probe prompts are absent from train.
- [ ] Run; expect fail.
- [ ] Implement: copy v2 eval verbatim; author 120 identity prompts across direct/correction/casual/technical/continuity, disjoint from training text.
- [ ] Run; expect PASS. Commit.

### Task 8: assemble 14,000

**Files:** Create `scripts/assemble_v3.py`, test in `tests/test_dataset_v3.py`.

- [ ] Test: 14,000 rows, section counts match, no duplicate text, no eval/probe leakage, `section` set.
- [ ] Run; expect fail.
- [ ] Implement: merge the seven chunk files, assert counts, replace eval/probe collisions with surplus general, shuffle with `seed`, write `data/final_v3/train.jsonl`.
- [ ] Run; expect PASS. Commit.

### Task 9: validate v3

**Files:** Create `scripts/validate_v3.py`, test in `tests/test_dataset_v3.py`.

- [ ] Test: all v3 gates return `ok=True` (counts, sections, no system role, single terminator, tool validity, disjoint eval, licence clean, no refusal, no code fences, no lore, no empty think).
- [ ] Run; expect fail.
- [ ] Implement: mirror `validate_v2` with v3 paths/counts and the extended licence set.
- [ ] Run; expect PASS. Commit.

### Task 10: Kaggle config, notebook, static gates

**Files:** Create `scripts/kaggle_run_v3.py`, `scripts/build_full_notebook_v3.py`, `notebooks/kaggle_full_v3.ipynb`, `configs/kaggle_full_v3.json`, `configs/smoke_local_v3.json`; modify `scripts/check_input_layout.py`, `scripts/validate_notebook.py`; test in `tests/test_dataset_v3.py`.

- [ ] Test: notebook config cell executes clean against a mirrored mount (reuse the v2 regression pattern); static validation profile `v3` is green; input layout `v3` is green.
- [ ] Run; expect fail.
- [ ] Implement: derive steps from 14,000 (2 epochs, batch 16 → 1,750); v3 notebook hardcodes `data/final_v3/` and 14,000/140; add `v3` profiles.
- [ ] Run; expect PASS. Commit.

### Task 11: local smoke

**Files:** `configs/smoke_local_v3.json`; use `scripts/run_smoke_local.py --config`.

- [ ] Run 200 steps on `data/final_v3/train.jsonl`; expect `ok: true`, six checks true, loss decreasing.
- [ ] Commit the smoke config/result. **No Kaggle submission.**

### Task 12: data review and submission gate

- [ ] Produce `docs/data_v3_review.md` with section/bucket tables and 5 sample rows per new slice.
- [ ] User reviews the data. Only then: build the v3 dataset, push the v3 kernel, and monitor. **Requires explicit approval.**

## Verification

- `pytest tests -q` → all green, including the new v3 notebook-cell execution test.
- `python scripts/validate_v3.py` → every gate true.
- `python scripts/run_smoke_local.py --config configs/smoke_local_v3.json` → `ok: true`.
- Manual: 5 random rows per new slice read end-to-end before training.