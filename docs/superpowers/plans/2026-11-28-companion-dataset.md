# Companion Dataset Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Produce the single curated SFT dataset (~11k examples) and held-out eval set for one stacked LoRA run of Qwen3.5-2B-abliterated, covering general capability plus the Kokomi/Azelf persona.

**Architecture:** Python scripts fetch permissive open instruction corpora, apply quality- and task-aware curation to ~9,000 general examples, combine them with ~2,150 original persona/tool/correction examples, decontaminate against a held-out set, and emit a single JSONL in the Qwen3.5 chat format. A validation suite enforces identity, no-lore, template, diversity, and license constraints before any Kaggle time is spent.

**Tech Stack:** Python 3.11+, `datasets`, `huggingface_hub`, `pytest`, JSONL, Qwen3.5 chat template, Unsloth/Transformers v5 for the later training step.

**Spec:** `AI_Companion_Project_Brief.md`

---

## Global Constraints

- 2B only; no 0.8B or 4B work.
- Non-thinking default; exact Qwen3.5 chat template and EOS token everywhere.
- Training is 16-bit LoRA on a frozen base — never QLoRA.
- Identity baked into LoRA: Sangonomiya Kokomi / Kokomi, she/her, married to Azelf, AI assistant/companion, not an autonomous agent.
- No Genshin lore or fictional facts in training data; no copied game dialogue; original examples only.
- General data only from license-allowlisted subsets; record a license ledger.
- One stacked training phase; 200-step local smoke test on RTX 3050 before Kaggle.
- Held-out eval set (~100 cases) is never trained on.
- Workspace is not a git repo: each task ends with a snapshot via `python scripts/snapshot.py --tag <tag>` instead of a git commit.

---

## Review Focus

- **Identity without a system prompt** — a reasonable person expects the assistant to state name, gender, spouse, and role even with no system prompt. Test in Task 4: identity records assert all four facts across >=20 distinct phrasings.
- **Lore leakage** — no game lore may enter the dataset. Test in Task 6: scan all persona records for the banned-term allowlist and fail on any hit.
- **Template/EOS mismatch** — a wrong chat template or missing EOS is the most common cause of degraded fine-tunes. Test in Task 5: every assembled record parses with the Qwen3.5 template and ends with the pinned EOS token.
- **General-capability collapse** — persona data must not drown out general ability. Test in Task 6: general records >=60% of train set and all six task categories are present with >=100 examples each.
- **License violation** — unpermitted source subsets must never enter the data. Test in Task 2 and Task 6: every general record carries an allowlisted source id.

---

## File Structure

- `scripts/config.py` — all pinned counts, paths, source allowlist, banned terms, identity constants.
- `scripts/snapshot.py` — copies the working tree's `data/` and `docs/` into `snapshots/<tag>/`.
- `scripts/fetch_open_data.py` — downloads allowlisted corpora, writes raw shards + license ledger.
- `scripts/curate_general.py` — quality/task-aware curation, writes `data/general/curated_general.jsonl`.
- `scripts/generate_persona.py` — template-driven original persona/tool/correction examples.
- `scripts/assemble.py` — merges, formats, decontaminates, splits train/eval.
- `scripts/validate.py` — runs all Review Focus checks.
- `scripts/smoke_test_config.py` — emits the 200-step local training config.
- `data/persona/*.jsonl` — one file per persona category.
- `data/general/curated_general.jsonl` — 9,000 general records.
- `data/final/train.jsonl`, `data/final/eval.jsonl`.
- `docs/data_sources.md` — source ids, licenses, counts.
- `tests/test_dataset.py` — all dataset assertions.

---

### Task 1: Configuration and snapshot tooling

**Files:**
- Create: `scripts/config.py`, `scripts/snapshot.py`, `tests/test_dataset.py`

**Interfaces:**
- Produces: `COUNTS`, `PATHS`, `SOURCE_ALLOWLIST`, `BANNED_TERMS`, `IDENTITY` constants; `snapshot(tag: str) -> Path`.

- [ ] **Step 1: Write the failing test**

```python
def test_config_pins_counts():
    from scripts.config import COUNTS
    assert COUNTS["general"] == 9000
    assert COUNTS["identity"] == 150
    assert COUNTS["train_total"] == sum(COUNTS[k] for k in COUNTS if k != "eval")
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_dataset.py::test_config_pins_counts -v`
Expected: FAIL (module not found)

- [ ] **Step 3: Implement `scripts/config.py` and `scripts/snapshot.py`**

Pin counts: general 9000, identity 150, casual 300, affection 200, research 200, documents 200, tool_calls 600, ambiguous 150, corrections 200, memory 150, eval 100. Pin paths under `data/`. Pin `SOURCE_ALLOWLIST` to the three vetted corpora. Pin `BANNED_TERMS` (Genshin, Watatsumi, Archon, Vision, elemental, Divine Priestess, Inazuma, etc.). Pin `IDENTITY` (full_name, common_name, gender, spouse, role). `snapshot(tag)` copies `data/` and `docs/` to `snapshots/<tag>/` and returns the path.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_dataset.py::test_config_pins_counts -v`
Expected: PASS

- [ ] **Step 5: Snapshot**

Run: `python scripts/snapshot.py --tag task-1`
Expected: `snapshots/task-1/` exists with `data/` and `docs/`

---

### Task 2: Fetch open corpora with license ledger

**Files:**
- Create: `scripts/fetch_open_data.py`, `docs/data_sources.md`
- Test: `tests/test_dataset.py`

**Interfaces:**
- Consumes: `SOURCE_ALLOWLIST`, `PATHS` from Task 1.
- Produces: `data/general/raw/*.jsonl` shards with `source_id` on every record; `docs/data_sources.md`.

- [ ] **Step 1: Write the failing test**

```python
def test_raw_records_have_allowlisted_source():
    from scripts.config import SOURCE_ALLOWLIST
    records = read_jsonl("data/general/raw/all.jsonl")
    assert records, "no raw records fetched"
    assert all(r["source_id"] in SOURCE_ALLOWLIST for r in records)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_dataset.py::test_raw_records_have_allowlisted_source -v`
Expected: FAIL (file missing)

- [ ] **Step 3: Implement `scripts/fetch_open_data.py`**

Fetch `aladinDJ/tulutalk-annotated`, `HuggingFaceTB/smoltalk`, and `allenai/tulu-3-sft-mixture` via `datasets.load_dataset`. Keep only subsets whose license permits fine-tuning; record each subset id, license, and row count in `docs/data_sources.md`. Write records with `source_id`, `messages`, `task_category`, `turn_count`, `input_quality`, `reward`, and `license`.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_dataset.py::test_raw_records_have_allowlisted_source -v`
Expected: PASS

- [ ] **Step 5: Snapshot**

Run: `python scripts/snapshot.py --tag task-2`

---

### Task 3: Quality- and task-aware general curation

**Files:**
- Create: `scripts/curate_general.py`
- Modify: `data/general/curated_general.jsonl`
- Test: `tests/test_dataset.py`

**Interfaces:**
- Consumes: `data/general/raw/all.jsonl` from Task 2.
- Produces: `data/general/curated_general.jsonl` with exactly 9,000 records and a `task_category` field.

- [ ] **Step 1: Write the failing test**

```python
def test_general_is_9000_and_task_diverse():
    records = read_jsonl("data/general/curated_general.jsonl")
    assert len(records) == 9000
    cats = {r["task_category"] for r in records}
    assert {"instruction_following", "information_seeking", "code",
            "math", "creative_writing", "reasoning"} <= cats
    assert all(r["source_id"] in SOURCE_ALLOWLIST for r in records)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_dataset.py::test_general_is_9000_and_task_diverse -v`
Expected: FAIL

- [ ] **Step 3: Implement `scripts/curate_general.py`**

Select multi-turn samples with excellent input quality and reward 5; single-turn samples with excellent input quality and above-median reward. Then add back underrepresented categories with relaxed thresholds until each required category has >=100 samples. Stratify to exactly 9,000. Never filter on quality alone.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_dataset.py::test_general_is_9000_and_task_diverse -v`
Expected: PASS

- [ ] **Step 5: Snapshot**

Run: `python scripts/snapshot.py --tag task-3`

---

### Task 4: Original persona and tool-call examples

**Files:**
- Create: `scripts/generate_persona.py`, `data/persona/*.jsonl`
- Test: `tests/test_dataset.py`

**Interfaces:**
- Consumes: `IDENTITY`, `BANNED_TERMS`, `COUNTS` from Task 1.
- Produces: nine JSONL files under `data/persona/` with exact counts from `COUNTS`; each record has `messages`, `category`, `identity_flags`.

- [ ] **Step 1: Write the failing tests**

```python
def test_identity_repeated_across_phrasings():
    recs = read_jsonl("data/persona/identity.jsonl")
    assert len(recs) == COUNTS["identity"]
    texts = [serialize(r["messages"]) for r in recs]
    assert sum("Sangonomiya Kokomi" in t for t in texts) >= 20
    assert sum("Azelf" in t for t in texts) >= 20
    assert sum("wife" in t.lower() for t in texts) >= 20

def test_no_lore_in_persona():
    for path in persona_files():
        for r in read_jsonl(path):
            text = serialize(r["messages"]).lower()
            assert not any(term.lower() in text for term in BANNED_TERMS)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_dataset.py -k "identity_repeated or no_lore" -v`
Expected: FAIL

- [ ] **Step 3: Implement `scripts/generate_persona.py`**

Write original, varied examples for each category. Identity: many phrasings of name, gender, spouse, role. Affection: mundane married life, gentle teasing, repair moments, low-energy-but-present. Tool calls: strict JSON schemas and correct tool selection. Corrections: uncertainty, apology, safe redirection. Memory callbacks: specific recall of Azelf details. Every record must pass the banned-term check.

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_dataset.py -k "identity_repeated or no_lore" -v`
Expected: PASS

- [ ] **Step 5: Snapshot**

Run: `python scripts/snapshot.py --tag task-4`

---

### Task 5: Assemble, decontaminate, and format

**Files:**
- Create: `scripts/assemble.py`
- Modify: `data/final/train.jsonl`, `data/final/eval.jsonl`
- Test: `tests/test_dataset.py`

**Interfaces:**
- Consumes: `data/general/curated_general.jsonl` (Task 3) and `data/persona/*.jsonl` (Task 4).
- Produces: `data/final/train.jsonl` and `data/final/eval.jsonl` in Qwen3.5 chat format with EOS.

- [ ] **Step 1: Write the failing test**

```python
def test_assembly_template_eos_and_decontamination():
    train = read_jsonl("data/final/train.jsonl")
    evals = read_jsonl("data/final/eval.jsonl")
    assert all(is_qwen35_chat(r) for r in train + evals)
    assert all(ends_with_eos(r) for r in train + evals)
    assert len(evals) == COUNTS["eval"]
    assert not (set(norm(r) for r in train) & set(norm(r) for r in evals))
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_dataset.py::test_assembly_template_eos_and_decontamination -v`
Expected: FAIL

- [ ] **Step 3: Implement `scripts/assemble.py`**

Merge all sources, apply the Qwen3.5 chat template with the pinned EOS token, deduplicate by normalized text, hold out 100 stratified eval records, shuffle train, and write both files.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_dataset.py::test_assembly_template_eos_and_decontamination -v`
Expected: PASS

- [ ] **Step 5: Snapshot**

Run: `python scripts/snapshot.py --tag task-5`

---

### Task 6: Validation suite and local smoke-test config

**Files:**
- Create: `scripts/validate.py`, `scripts/smoke_test_config.py`
- Test: `tests/test_dataset.py`

**Interfaces:**
- Consumes: `data/final/train.jsonl`, `data/final/eval.jsonl`.
- Produces: `configs/smoke_local.json` with 200-step settings for the RTX 3050.

- [ ] **Step 1: Write the failing test**

```python
def test_general_majority_and_smoke_config():
    train = read_jsonl("data/final/train.jsonl")
    assert sum(r["category"] == "general" for r in train) / len(train) >= 0.60
    cfg = json.load(open("configs/smoke_local.json"))
    assert cfg["max_steps"] == 200
    assert cfg["load_in_4bit"] is False
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_dataset.py::test_general_majority_and_smoke_config -v`
Expected: FAIL

- [ ] **Step 3: Implement `scripts/validate.py` and `scripts/smoke_test_config.py`**

`validate.py` runs every Review Focus check and prints a pass/fail table. `smoke_test_config.py` writes 200-step settings: 16-bit LoRA, rank 16, LR 2e-5, seq length 2048, batch 1 with gradient accumulation, checkpointing on, thinking off.

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_dataset.py -v`
Expected: ALL PASS

- [ ] **Step 5: Snapshot**

Run: `python scripts/snapshot.py --tag task-6`

---

### Task 7: Kaggle run package

**Files:**
- Create: `configs/kaggle_full.json`, `docs/run_order.md`
- Test: `tests/test_dataset.py`

**Interfaces:**
- Consumes: `configs/smoke_local.json`, `data/final/train.jsonl`.
- Produces: full-run config and a short operator runbook.

- [ ] **Step 1: Write the failing test**

```python
def test_kaggle_config_matches_spec():
    cfg = json.load(open("configs/kaggle_full.json"))
    assert cfg["stacked_phase"] is True
    assert cfg["learning_rate"] == 2e-5
    assert cfg["save_steps"] > 0
    assert cfg["dataset"] == "data/final/train.jsonl"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_dataset.py::test_kaggle_config_matches_spec -v`
Expected: FAIL

- [ ] **Step 3: Implement configs and runbook**

Pin one stacked phase, 16-bit LoRA, LR 2e-5, frequent checkpoints, ranked checkpoint evaluation. Runbook: local smoke test → Kaggle full run → evaluate checkpoints → merge FP16 master → quantize Q4 → benchmark → deploy.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_dataset.py::test_kaggle_config_matches_spec -v`
Expected: PASS

- [ ] **Step 5: Snapshot**

Run: `python scripts/snapshot.py --tag task-7`

---

### Task 8: Kaggle preflight gate (mandatory before any full run)

**Files:**
- Create: `configs/kaggle_preflight.json`, `notebooks/kaggle_preflight.ipynb`, `docs/kaggle_preflight.md`, `scripts/validate_notebook.py`
- Test: `tests/test_dataset.py`

**Interfaces:**
- Consumes: `configs/kaggle_full.json`, `configs/smoke_local.json`, `data/final/train.jsonl`.
- Produces: a 20-step Kaggle dry-run notebook, a local static validator, and a pass/fail checklist that must be green before the full run is submitted.

**Rationale:** A prior Kaggle session queued ~24h and died after two minutes from a
code bug. The full run must never be submitted without a minimal dry run on Kaggle's
actual GPUs first. A separate prior attempt burned two 16-hour queues on a notebook
syntax error and a deprecated CLI flag — so the *exact notebook source* must also be
statically validated locally before every submission.

- [ ] **Step 1: Write the failing test**

```python
def test_preflight_config_and_static_validation():
    cfg = json.load(open("configs/kaggle_preflight.json"))
    assert cfg["max_steps"] == 20
    assert cfg["load_in_4bit"] is False
    assert cfg["fail_on_any_error"] is True
    assert cfg["dataset"] == "data/final/train.jsonl"
    assert Path("notebooks/kaggle_preflight.ipynb").exists()
    from scripts.validate_notebook import validate_notebook_source
    report = validate_notebook_source("notebooks/kaggle_preflight.ipynb")
    assert report["ok"] is True
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_dataset.py::test_preflight_config_is_strict_and_minimal -v`
Expected: FAIL

- [ ] **Step 3: Implement preflight config, notebook, and checklist**

Notebook loads the abliterated base with Transformers v5 + Unsloth 16-bit LoRA,
prints `torch.cuda.get_device_name(0)` and `torch.cuda.is_bf16_supported()`, applies
the Qwen3.5 chat template to 20 records, runs 20 training steps, saves a tiny adapter,
and writes a JSON result file. Checklist: GPU detected, BF16 flag recorded, no OOM,
template parses, EOS present, loss finite and decreasing, adapter saved. `fail_on_any_error`
must be true so the dry run stops at the first fault.

Also implement `scripts/validate_notebook.py` with `validate_notebook_source(path) -> dict`.
It must statically validate the **exact source that will be submitted**: parse every
code cell with `ast.parse` (a broken quote fails here), reject CLI flags not on the
pinned allowlist (deprecated flags fail here), verify cell ordering so data-copy cells
precede training, verify all referenced local paths exist, and check config parity with
`configs/kaggle_preflight.json`. Save a pass/fail report to
`docs/kaggle_preflight_static_report.json`. This is the direct defense against the
prior two 16-hour queue losses.

- [ ] **Step 4: Run local gates before any submission**

Run, in order, from the workspace root:
1. `.superpowers/venv/Scripts/python.exe -m pytest tests/test_dataset.py -q`
2. `.superpowers/venv/Scripts/python.exe scripts/validate.py`
3. `.superpowers/venv/Scripts/python.exe scripts/kaggle_run.py --check-only`
4. If an RTX 3050 is available: the 200-step local smoke test from `configs/smoke_local.json`.

Record every command and its output in `docs/kaggle_preflight.md`. No submission is
allowed while any gate is not green.

- [ ] **Step 5: Run test to verify it passes**

Run: `pytest tests/test_dataset.py::test_preflight_config_and_static_validation -v`
Expected: PASS

- [ ] **Step 6: Snapshot**

Run: `python scripts/snapshot.py --tag task-8`

**Operator gate (manual, non-negotiable):**
1. Never submit anything to Kaggle without all Step 4 local gates green and the
   static validation report showing `ok: true` for the exact notebook source.
2. Submit the 20-step preflight notebook first. Only when every checklist item is
   green may `configs/kaggle_full.json` be submitted.
3. After submission, make **no edits** to a queued notebook. If a defect is found,
   cancel the queued run, fix, re-validate statically, and resubmit from scratch —
   never patch a live queue.
4. The Kaggle API is used only for status checks. Any submission requires the user's
   explicit go-ahead.
