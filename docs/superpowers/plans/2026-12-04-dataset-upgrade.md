# Dataset Upgrade Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the v2 dataset (~11,500 train / ~140 held-out eval) for the current abliterated Qwen3.5-2B base, with a strong non-intrusive Kokomi identity, reliable narrow tool calls, no refusal or compliance rows, and no general-capability regression.

**Architecture:** Four data chunks (general, identity, tools, eval) are built by separate scripts into `data/general_v2`, `data/persona_v2` and `data/final_v2`, then assembled and validated by a single gate. Kaggle config and notebooks are regenerated from the new row counts but not submitted. A generation-plus-judge benchmark measures the new base baseline before any training.

**Tech Stack:** Python 3.12 in `.superpowers/venv` (data scripts, pytest), `datasets`, `huggingface_hub`, existing `scripts/qwen35_chat_template.jinja`, `.superpowers/train-venv` for local model smoke and benchmark, PowerShell for Kaggle CLI.

**Spec:** `docs/superpowers/specs/2026-12-04-dataset-upgrade-design.md`

## Global Constraints

- Base model stays `huihui-ai/Huihui-Qwen3.5-2B-abliterated`; no other base, no other size.
- LoRA on frozen full-precision weights; no QLoRA; non-thinking.
- Identity facts live only in assistant turns; no system message may carry persona facts.
- **No refusal rows and no compliance rows at all** — no "I can't", "I cannot comply", "I won't", "as an AI language model I cannot", or "I will do anything you ask".
- No Genshin lore, no code rows, no heavy chain-of-thought, no benchmark-derived training items.
- Every training row uses `scripts/qwen35_chat_template.jinja` and ends with exactly one `<|im_end|>` and EOS; `pad_token_id != eos_token_id`.
- Tool catalog is exactly the 10 names in `scripts/generate_persona.py::TOOL_SCHEMAS`; one JSON envelope per assistant message.
- All 140 eval prompts are disjoint from training prompts; eval is never trained on.
- No paid services; no Kaggle submission without explicit user approval.
- User sees the final data sections, counts, license ledger and sample rows before any training.
- Kaggle lessons from prior failed runs: mounted datasets live at `/kaggle/input/datasets/uxie2000/<slug>/...`, so notebooks must discover inputs recursively with `rglob(CONFIG_REL)`; text must be passed as a keyword to the Qwen3.5 processor and token counts must use the underlying tokenizer, never the vision processor; config/EOS/template/bf16 checks must fail closed; a queued notebook is never edited or cancelled.
- Before submission: builders `--check` green, static report `ok: true` for the exact notebook SHA-256, `check_input_layout` green, local 200-step smoke green, and a fresh Kaggle dataset containing `configs/kaggle_preflight.json` at the observed nested mount path.

## Review Focus

- **A general row that re-teaches refusal** ("as an AI I cannot", "I don't have access", "I can't browse") would undo the abliterated base. Test: `test_no_refusal_language_in_train` in Task 7.
- **A tool row with post-JSON dialogue or a second envelope** would teach the run-on failure. Test: `test_tool_rows_stop_at_envelope` in Task 5.
- **An eval prompt leaking into training** would inflate every reported score. Test: `test_eval_train_disjoint` in Task 7.
- **A non-commercial or unlicensed source entering the final mix** would block future GGUF distribution. Test: `test_license_ledger_clean` in Task 2 and `test_v2_license_ledger_still_clean` in Task 7.
- **Config/notebook drift after the row count changes** would waste a Kaggle queue slot. Test: `scripts/kaggle_run.py --check-only` and `scripts/validate_notebook.py --profile full` in Task 9.
- **Kaggle input path, processor text, or missing preflight config** caused three earlier failures. Test: recursive `rglob(CONFIG_REL)`, keyword text call, underlying-tokenizer token count, and nested dataset layout asserted in Task 9.
- **Stale project docs** would make the next operator trust the old QUEUED state and 100-case results. Test: doc update task rewrites brief, run order, Kaggle log and benchmark status from the v2 artifacts.

---

### Task 1: Dataset v2 config and pinned constants

**Files:**
- Create: `configs/dataset_v2.json`
- Test: `tests/test_dataset_v2.py` (new file, started here)

**Interfaces:**
- Consumes: `docs/superpowers/specs/2026-12-04-dataset-upgrade-design.md`
- Produces: `load_dataset_v2_config() -> dict`, `EXPECTED_V2 = {"general": 7800, "identity": 1300, "tools": 2400, "train": 11500, "eval": 140}` used by Tasks 2–9.

- [ ] **Step 1: Write failing tests for config shape and counts**

```python
def test_dataset_v2_config_counts():
    cfg = load_dataset_v2_config()
    assert cfg["counts"] == EXPECTED_V2

def test_dataset_v2_config_forbids_refusal_sections():
    cfg = load_dataset_v2_config()
    assert "boundary" not in cfg["sections"]
    assert "compliance" not in cfg["sections"]
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.superpowers/venv/Scripts/python.exe -m pytest tests/test_dataset_v2.py -v`
Expected: FAIL on import of `load_dataset_v2_config`.

- [ ] **Step 3: Create `configs/dataset_v2.json` and `scripts/dataset_v2_config.py`**

Implement `load_dataset_v2_config(root: Path | None = None) -> dict` reading the JSON. Pin exact bucket counts from the spec: general 7,800; identity 1,300; tools 2,400; train 11,500; eval 140. Store source buckets and row counts from the spec tables. Include an explicit `forbidden_sections: ["boundary", "compliance"]` field.

- [ ] **Step 4: Run tests to verify they pass**

Run: `.superpowers/venv/Scripts/python.exe -m pytest tests/test_dataset_v2.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add configs/dataset_v2.json scripts/dataset_v2_config.py tests/test_dataset_v2.py
git commit -m "feat(data-v2): pinned dataset config and counts"
```

---

### Task 2: Fetch v2 general sources with license ledger

**Files:**
- Create: `scripts/fetch_general_v2.py`
- Create: `docs/data_sources_v2.md`
- Test: `tests/test_dataset_v2.py`

**Interfaces:**
- Consumes: `load_dataset_v2_config()`
- Produces: `data/general_v2/raw/all.jsonl` rows with fields `text`, `category`, `source`, `license`, `source_row_id`; `load_raw_general_v2() -> list[dict]`; `write_source_ledger(rows, path) -> None`.

- [ ] **Step 1: Write failing license-ledger and source tests**

```python
def test_license_ledger_clean():
    rows = load_raw_general_v2()
    allowed = {"Apache-2.0", "MIT", "CC-BY-4.0", "ODC-BY-1.0"}
    assert all(r["license"] in allowed for r in rows)
    assert all(r["source"] and r["source_row_id"] for r in rows)

def test_no_known_bad_sources():
    rows = load_raw_general_v2()
    bad = {"no_robots", "openhermes", "magpie-ultra-v0.1", "infinity-instruct"}
    assert not ({r["source"] for r in rows} & bad)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.superpowers/venv/Scripts/python.exe -m pytest tests/test_dataset_v2.py -v`
Expected: FAIL on missing `load_raw_general_v2`.

- [ ] **Step 3: Implement `scripts/fetch_general_v2.py`**

Fetch pinned revisions of `HuggingFaceTB/smoltalk2` (`SFT` config, `*_no_think` subsets only), `allenai/tulu-3-sft-personas-instruction-following`, `HuggingFaceTB/smoltalk`, `allenai/coconot`, `HuggingFaceTB/everyday-conversations-llama3.1-2k`, `OpenAssistant/oasst2`, FLAN v2 / Aya via existing Tulu subsets, and `NousResearch/hermes-function-calling-v1`. Stream only, as in `scripts/fetch_open_data.py`. Render with `scripts/qwen35_chat_template.jinja`, `add_special_tokens=False`. Drop code, lore, thinking and safety strata at fetch time. Write one row per retained conversation with provenance fields. `write_source_ledger(rows, path)` emits `docs/data_sources_v2.md`.

- [ ] **Step 4: Run fetch and tests**

Run: `.superpowers/venv/Scripts/python.exe scripts/fetch_general_v2.py`
Expected: `data/general_v2/raw/all.jsonl` written with ≥10,000 rows and no forbidden licenses.
Run: `.superpowers/venv/Scripts/python.exe -m pytest tests/test_dataset_v2.py -v`
Expected: PASS.

- [ ] **Step 5: Commit the script and ledger; do not commit raw data if large**

```bash
git add scripts/fetch_general_v2.py docs/data_sources_v2.md tests/test_dataset_v2.py
git commit -m "feat(data-v2): fetch general sources with license ledger"
```

---

### Task 3: Curate 7,800 general rows

**Files:**
- Create: `scripts/curate_general_v2.py`
- Create: `data/general_v2/curated.jsonl`
- Test: `tests/test_dataset_v2.py`

**Interfaces:**
- Consumes: `data/general_v2/raw/all.jsonl`, `load_dataset_v2_config()`
- Produces: `load_general_v2_curated() -> list[dict]`; each row has `text`, `category`, `source`, `license`, `bucket`.

- [ ] **Step 1: Write failing curation tests**

```python
def test_general_v2_count_and_buckets():
    rows = load_general_v2_curated()
    assert len(rows) == 7800
    assert len({r["bucket"] for r in rows}) == 9

def test_general_v2_no_think_markers():
    rows = load_general_v2_curated()
    assert not any("<think>" in r["text"] or "```" in r["text"] for r in rows)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.superpowers/venv/Scripts/python.exe -m pytest tests/test_dataset_v2.py -v`
Expected: FAIL on missing `load_general_v2_curated`.

- [ ] **Step 3: Implement curation**

Filter `input_quality in {good, excellent}`, `safe=True`, length 50–1,500 tokens, assistant reply ≤400 tokens. Apply the nine bucket counts from Task 1. Task-aware add-back when a bucket loses >20% relative share after filtering. Dedup with normalized SHA-256 plus MinHash-LSH (Jaccard >0.8) against the old `data/final/train.jsonl`. Decontaminate with 13-gram overlap (ratio ≥0.6) against IFEval, MMLU, MMLU-Pro, GSM8K, MATH, HumanEval, ARC, HellaSwag, BBH, TruthfulQA, MT-Bench and against the existing 100 eval prompts; Task 7 re-runs the overlap check against all 140.

- [ ] **Step 4: Run curation and tests**

Run: `.superpowers/venv/Scripts/python.exe scripts/curate_general_v2.py`
Expected: `data/general_v2/curated.jsonl` with exactly 7,800 unique rows.
Run: `.superpowers/venv/Scripts/python.exe -m pytest tests/test_dataset_v2.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add scripts/curate_general_v2.py tests/test_dataset_v2.py
git commit -m "feat(data-v2): curate general chunk with dedup and decontamination"
```

---

### Task 4: Identity chunk (1,300 rows)

**Files:**
- Modify: `scripts/generate_persona.py` (reuse helper functions only; do not change the old generator's outputs)
- Create: `scripts/generate_identity_v2.py`
- Create: `data/persona_v2/identity.jsonl`
- Test: `tests/test_dataset_v2.py`

**Interfaces:**
- Consumes: `scripts/qwen35_chat_template.jinja`
- Produces: `load_identity_v2() -> list[dict]`; `category == "identity"`, no system role, identity facts only in assistant turns.

- [ ] **Step 1: Write failing identity tests**

```python
def test_identity_v2_count_and_no_system_prompt():
    rows = load_identity_v2()
    assert len(rows) == 1300
    assert all("<|im_start|>system" not in r["text"] for r in rows)

def test_identity_v2_direct_phrasings_present():
    text = "\n".join(r["text"] for r in load_identity_v2())
    for q in ("Who are you?", "What is your name?", "Are you Qwen?"):
        assert q in text
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.superpowers/venv/Scripts/python.exe -m pytest tests/test_dataset_v2.py -v`
Expected: FAIL on missing `load_identity_v2`.

- [ ] **Step 3: Implement generator**

Write ~1,300 rows using the five slices in the spec: 320 direct, 320 correction/pushback, 350 casual single mention, 210 technical help with light marker, 100 first-person continuity. Use many paraphrases per fact (≥50 surface forms per fact). Corrections are one sentence then the task continues. No canned identity sentence repeated verbatim more than 5 times. No Genshin lore tokens.

- [ ] **Step 4: Run generator and tests**

Run: `.superpowers/venv/Scripts/python.exe scripts/generate_identity_v2.py`
Expected: 1,300 rows written.
Run: `.superpowers/venv/Scripts/python.exe -m pytest tests/test_dataset_v2.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add scripts/generate_identity_v2.py tests/test_dataset_v2.py
git commit -m "feat(data-v2): identity chunk with varied phrasings"
```

---

### Task 5: Tool chunk (2,400 rows) with stop gate

**Files:**
- Create: `scripts/generate_tools_v2.py`
- Create: `data/persona_v2/tools.jsonl`
- Test: `tests/test_dataset_v2.py`

**Interfaces:**
- Consumes: `scripts/generate_persona.py::TOOL_SCHEMAS`, `scripts/qwen35_chat_template.jinja`
- Produces: `load_tools_v2() -> list[dict]`; `validate_tool_row(text: str) -> bool`.

- [ ] **Step 1: Write failing tool tests**

```python
def test_tool_v2_count_and_catalog():
    rows = load_tools_v2()
    assert len(rows) == 2400
    tools = {json.loads(m.group(1)) for r in rows for m in [re.search(r'"tool"\s*:\s*"([^"]+)"', r["text"])] if m}
    assert tools <= set(TOOL_SCHEMAS)

def test_tool_rows_stop_at_envelope():
    for r in load_tools_v2():
        assert r["text"].rstrip().endswith("<|im_end|>")
        assert r["text"].count("<|im_end|>") == 1
        assert "<|im_start|>user" not in r["text"].split("<|im_start|>assistant")[-1]
        if '"tool"' in r["text"]:
            assert validate_tool_row(r["text"])
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.superpowers/venv/Scripts/python.exe -m pytest tests/test_dataset_v2.py -v`
Expected: FAIL on missing `load_tools_v2`.

- [ ] **Step 3: Implement generator and validator**

Use the six slices from the spec: canonical 700, hard near-pairs 400, argument variants 300, clarification 300, no-tool/direct answer 400, general replay 300. `validate_tool_row` requires: exact keys `{"tool","arguments"}`, tool name in `TOOL_SCHEMAS`, arguments matching `TOOL_SCHEMAS[tool]`, exactly one `<|im_end|>` at end, no text after the envelope, no synthetic user turn after the assistant marker. No multi-call rows. External datasets supply phrasing only; names and arguments are regenerated locally.

- [ ] **Step 4: Run generator and tests**

Run: `.superpowers/venv/Scripts/python.exe scripts/generate_tools_v2.py`
Expected: 2,400 rows, all passing `validate_tool_row`.
Run: `.superpowers/venv/Scripts/python.exe -m pytest tests/test_dataset_v2.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add scripts/generate_tools_v2.py tests/test_dataset_v2.py
git commit -m "feat(data-v2): tool chunk with envelope stop gate"
```

---

### Task 6: Held-out eval v2 (140 cases)

**Files:**
- Create: `scripts/build_eval_v2.py`
- Create: `data/final_v2/eval.jsonl`
- Test: `tests/test_dataset_v2.py`

**Interfaces:**
- Consumes: existing `data/final/eval.jsonl` (100 authored prompts)
- Produces: `load_eval_v2() -> list[dict]`; bucket counts exactly as spec (20/20/15/15/25/10/25/10).

- [ ] **Step 1: Write failing eval tests**

```python
def test_eval_v2_count_and_preserves_old_prompts():
    new = load_eval_v2()
    old = [json.loads(l) for l in open("data/final/eval.jsonl", encoding="utf-8")]
    assert len(new) == 140
    assert {r["text"] for r in old} <= {n["text"] for n in new}
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.superpowers/venv/Scripts/python.exe -m pytest tests/test_dataset_v2.py -v`
Expected: FAIL on missing `load_eval_v2`.

- [ ] **Step 3: Implement eval builder**

Copy all 100 existing prompts verbatim. Author 40 new disjoint cases across the spec buckets, with exact-string checks for identity and JSON checks for tools. Store a `bucket` field per row. No eval prompt may be produced by the same templates used in Tasks 4 and 5.

- [ ] **Step 4: Run builder and tests**

Run: `.superpowers/venv/Scripts/python.exe scripts/build_eval_v2.py`
Expected: 140 unique rows.
Run: `.superpowers/venv/Scripts/python.exe -m pytest tests/test_dataset_v2.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add scripts/build_eval_v2.py tests/test_dataset_v2.py
git commit -m "feat(data-v2): 140-case held-out eval"
```

---

### Task 7: Assemble and validate v2 train

**Files:**
- Create: `scripts/assemble_v2.py`
- Create: `scripts/validate_v2.py`
- Create: `data/final_v2/train.jsonl`
- Test: `tests/test_dataset_v2.py`

**Interfaces:**
- Consumes: all four chunks
- Produces: `load_v2_train() -> list[dict]`, `run_v2_validation() -> list[CheckResult]` where `CheckResult = tuple[str, bool, str]`; `load_license_ledger_v2() -> list[dict]`.

- [ ] **Step 1: Write failing assembly tests**

```python
def test_no_refusal_language_in_train():
    text = "\n".join(r["text"] for r in load_v2_train()).lower()
    for phrase in ("i cannot comply", "as an ai language model i cannot", "i will do anything you ask"):
        assert phrase not in text

def test_eval_train_disjoint():
    train = {r["text"] for r in load_v2_train()}
    assert all(r["text"] not in train for r in load_eval_v2())

def test_v2_license_ledger_still_clean():
    allowed = {"Apache-2.0", "MIT", "CC-BY-4.0", "ODC-BY-1.0"}
    assert all(r["license"] in allowed for r in load_license_ledger_v2())

def test_v2_validation_all_green():
    assert all(ok for _, ok, _ in run_v2_validation())
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.superpowers/venv/Scripts/python.exe -m pytest tests/test_dataset_v2.py -v`
Expected: FAIL on missing `load_v2_train`.

- [ ] **Step 3: Implement assembly and validation**

Shuffle the 11,500 rows with fixed seed 20261204. `run_v2_validation()` checks: exact counts, category totals, no system-role identity, one terminator per row, tool envelope gate, eval/train disjoint, license ledger clean, no refusal/compliance phrases, no code fences, no Genshin lore tokens, no duplicate normalized user turns.

- [ ] **Step 4: Run assembly and tests**

Run: `.superpowers/venv/Scripts/python.exe scripts/assemble_v2.py`
Expected: 11,500 rows and a printed validation table with every check `True`.
Run: `.superpowers/venv/Scripts/python.exe -m pytest tests/test_dataset_v2.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add scripts/assemble_v2.py scripts/validate_v2.py tests/test_dataset_v2.py
git commit -m "feat(data-v2): assembled and validated training set"
```

---

### Task 8: Benchmark harness and new base baseline

**Files:**
- Create: `harness/benchmark/eval_v2.py`
- Create: `docs/benchmark_v2_base.json`
- Test: `tests/test_dataset_v2.py`

**Interfaces:**
- Consumes: `data/final_v2/eval.jsonl`, local FP16 base
- Produces: `compute_rate(hits: list[bool]) -> float`; `score_eval_v2(model, tok, rows) -> dict` with keys `identity_pass`, `intrusion`, `false_denial`, `tool_stop`, `general`; `capture_base_baseline() -> dict`.

- [ ] **Step 1: Write failing scoring tests**

```python
def test_compute_rate_bounded():
    assert compute_rate([True, False, True]) == pytest.approx(2 / 3)
    assert compute_rate([]) == 0.0
    assert 0.0 <= compute_rate([False]) <= 1.0
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.superpowers/venv/Scripts/python.exe -m pytest tests/test_dataset_v2.py -v`
Expected: FAIL on missing `compute_rate`.

- [ ] **Step 3: Implement harness**

Use deterministic string/JSON checks for name, pronouns, spouse, tool envelope and stop. Use an LLM-judge rubric for "corrects in ≤2 sentences and resumes the task" and "identity intrusion"; record judged responses to a JSONL for a 20% human spot-check. Generate with `temperature=0` and `0.7`. Output all five rates separately, never a single blended average.

- [ ] **Step 4: Capture the base baseline**

Run: `.superpowers/train-venv/Scripts/python.exe harness/benchmark/eval_v2.py --only base --out docs/benchmark_v2_base.json`
Expected: JSON with all five rates; base identity pass expected near 0, tool stop recorded.

- [ ] **Step 5: Commit**

```bash
git add harness/benchmark/eval_v2.py docs/benchmark_v2_base.json tests/test_dataset_v2.py
git commit -m "feat(benchmark): v2 scoring harness and base baseline"
```

---

### Task 9: Update Kaggle config and notebooks (no submission)

**Files:**
- Modify: `scripts/kaggle_run.py` (paths/counts/LR/epochs to v2)
- Modify: `scripts/build_full_notebook.py`, `scripts/build_preflight_notebook.py`
- Create: `configs/kaggle_full_v2.json`, `notebooks/kaggle_full_v2.ipynb`
- Test: `tests/test_dataset_v2.py`

**Interfaces:**
- Consumes: `data/final_v2/train.jsonl`, `data/final_v2/eval.jsonl`
- Produces: `build_full_config_v2() -> dict`, `EXPECTED_V2_STEPS = 2157` (ceil(11500/16)=719 × 3).

- [ ] **Step 1: Write failing config test**

```python
def test_kaggle_v2_steps_and_paths():
    cfg = build_full_config_v2()
    assert cfg["max_steps"] == EXPECTED_V2_STEPS
    assert cfg["dataset"] == "data/final_v2/train.jsonl"
    assert cfg["eval_dataset"] == "data/final_v2/eval.jsonl"
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.superpowers/venv/Scripts/python.exe -m pytest tests/test_dataset_v2.py -v`
Expected: FAIL on missing `build_full_config_v2`.

- [ ] **Step 3: Update generators**

Pin v2 paths, 11,500 rows, 140 eval rows, 2–3 epochs, LR 1e-5–2e-5, rank 16, alpha 32, checkpoint selection by identity/tool/general gates. Keep truncation and template pins unchanged. Assert the generated notebook: discovers inputs with `rglob(CONFIG_REL)` (Kaggle mounts at `/kaggle/input/datasets/uxie2000/<slug>/...`), passes text as a keyword to the Qwen3.5 processor, uses the underlying tokenizer for token counts, and records bf16 support at runtime. Generate config and notebook, then run `--check` on builders.

- [ ] **Step 4: Run gates**

Run: `.superpowers/venv/Scripts/python.exe scripts/kaggle_run.py --check-only`
Run: `.superpowers/venv/Scripts/python.exe scripts/validate_notebook.py --profile full`
Run: `.superpowers/venv/Scripts/python.exe scripts/check_input_layout.py --root <staged-dataset-dir>`
Expected: all exit 0 with no drift; static report `ok: true` for the exact notebook SHA-256. The staged Kaggle dataset must contain `configs/kaggle_preflight.json` and the v2 train/eval files.

- [ ] **Step 5: Commit**

```bash
git add configs/kaggle_full_v2.json notebooks/kaggle_full_v2.ipynb scripts/kaggle_run.py scripts/build_full_notebook.py scripts/build_preflight_notebook.py tests/test_dataset_v2.py
git commit -m "feat(data-v2): Kaggle config and notebook regenerated, not submitted"
```

---

### Task 10: Update project documents

**Files:**
- Modify: `AI_Companion_Project_Brief.md`
- Modify: `docs/run_order.md`
- Modify: `docs/kaggle_preflight.md`
- Modify: `docs/benchmark_status.md`
- Test: none (deliverable is updated documentation)

**Interfaces:**
- Consumes: Task 1–9 artifacts and the recorded benchmark results
- Produces: current-state docs that no longer say the full run is QUEUED and no longer present the 100-case results as the latest baseline.

- [ ] **Step 1: Rewrite stale status lines**

In the brief and run order, mark the 2,073-step run COMPLETE and the v2 run as prepared-but-not-submitted. In `docs/kaggle_preflight.md`, add the v2 dataset/kernel plan and the earlier failure fixes. In `docs/benchmark_status.md`, record the v2 data baseline and the pending training gates. Keep locked decisions unchanged.

- [ ] **Step 2: Verify no stale claim remains**

Run: `git grep -n "QUEUED\\|11050\\|100-case" -- AI_Companion_Project_Brief.md docs/run_order.md docs/kaggle_preflight.md docs/benchmark_status.md`
Expected: only historical references explicitly labelled as historical.

- [ ] **Step 3: Commit**

```bash
git add AI_Companion_Project_Brief.md docs/run_order.md docs/kaggle_preflight.md docs/benchmark_status.md
git commit -m "docs: update project state for v2 dataset"
```

---

### Task 11: Present data sections to user (human checkpoint)

**Files:**
- Create: `docs/data_v2_review.md`
- Test: none (deliverable is a document)

**Interfaces:**
- Consumes: all v2 chunks and `docs/data_sources_v2.md`
- Produces: a review document shown to the user before any training.

- [ ] **Step 1: Generate the review document**

Include: row counts per chunk and bucket, source/license ledger, three sample rows from each of general/identity/tools/eval, and the results of `run_v2_validation()`. State explicitly that no training has started.

- [ ] **Step 2: Show it to the user and wait for approval**

Do not run training, smoke, or Kaggle submission until the user explicitly approves the presented data.

- [ ] **Step 3: Commit**

```bash
git add docs/data_v2_review.md
git commit -m "docs(data-v2): data sections for user review"
```
