# v6 Overtrigger Fix Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a v6 dataset and Kaggle-ready artifacts that keep v5's tool quality while fixing its tool-over-triggering on ordinary conversation, with checkpoint selection by generation gates.

**Architecture:** v6 reuses v5's general/reasoning/capability/instruction/truthful chunks unchanged, rebuilds only the identity and tools chunks with a different ratio: +600 no-tool conversational rows, direct/continuity restored verbatim from v3, canonical tool rows cut 2600 -> 1800, no_tool raised 100 -> 400. Everything is pinned by a config module and validated by gates before any submission.

**Tech Stack:** Python 3.14, jsonl datasets, pytest, the project's existing `render_qwen35` renderer, Unsloth/TRL for the Kaggle notebook, llama.cpp GGUF later.

**Spec:** `docs/superpowers/specs/2026-12-07-v6-overtrigger-fix-design.md`

## Global Constraints

- Base stays `huihui-ai/Huihui-Qwen3.5-2B-abliterated`; 2B only; no other base or model size.
- LoRA on frozen full-precision weights; no QLoRA; no second training phase.
- Non-thinking (`enable_thinking: false`), FP16 master merge later, Q4 GGUF via llama.cpp later.
- Persona baked into one model; no opt-in persona/capability adapters; no system prompt.
- No refusal rows and no compliance rows anywhere.
- No full RAG; fresh facts come from the narrow host tools only.
- Never train on `data/final_v5/eval.jsonl` (reused as v6 eval) or the 120-prompt probe.
- Kaggle upload/kernel push requires explicit operator approval; this plan stops before it.
- Data/tests venv: `C:\Users\Azelf\Documents\lorallm\.superpowers\venv\Scripts\python.exe`; training/benchmark venv: `...\train-venv\Scripts\python.exe`.

## Review Focus

- **Probe contamination** — new conversational prompts must not equal any of the 120 probe prompts; pinned by `test_v6_conversational_probe_disjoint` (Task 2).
- **Tool-over-triggering regression** — conversational answers must be plain text, never tool JSON; pinned by `test_v6_conversational_no_tool_json` (Task 2) and the `no_tool_plain_text` gate (Task 5).
- **v3 restoration drift** — direct/continuity rows must be byte-identical to v3 with no appended tails; pinned by `test_v6_direct_continuity_verbatim_from_v3` (Task 3).
- **Envelope concentration after the canonical cut** — fewer canonical rows must not let one envelope dominate; pinned by `test_v6_tool_envelope_validity` (Task 4) and `max_envelope_share_per_tool` in `run_v6_validation` (Task 5).
- **Kaggle config/notebook drift** — step count and path keys must match the pinned config and be consumed by the notebook; pinned by `test_v6_kaggle_steps_and_paths` (Task 6) and the static report (Task 8).

---

### Task 1: Pinned v6 dataset config

**Files:**
- Create: `configs/dataset_v6.json`
- Create: `scripts/dataset_v6_config.py`
- Test: `tests/test_dataset_v6.py`

**Interfaces:**
- Produces: `EXPECTED_V6`, `SLICE_KEYS`, `TRAIN_SECTIONS`, `load_dataset_v6_config(root: Path | str | None = None) -> dict`.

- [ ] **Step 1: Write the failing config tests**

In `tests/test_dataset_v6.py`, add:

```python
def test_v6_config_counts():
    from scripts.dataset_v6_config import EXPECTED_V6, load_dataset_v6_config
    cfg = load_dataset_v6_config()
    assert cfg["counts"] == EXPECTED_V6
    assert cfg["counts"]["train"] == 12300
    assert cfg["counts"]["eval"] == 140

def test_v6_config_slice_sums():
    from scripts.dataset_v6_config import SLICE_KEYS, TRAIN_SECTIONS, load_dataset_v6_config
    cfg = load_dataset_v6_config()
    for key, section in SLICE_KEYS.items():
        assert sum(cfg[key].values()) == cfg["counts"][section]
    assert sum(cfg["counts"][s] for s in TRAIN_SECTIONS) == cfg["counts"]["train"]

def test_v6_config_forbids_refusal_sections():
    from scripts.dataset_v6_config import load_dataset_v6_config
    cfg = load_dataset_v6_config()
    assert not set(cfg["sections"]) & set(cfg["forbidden_sections"])
    assert "boundary" not in cfg["sections"] and "compliance" not in cfg["sections"]
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/test_dataset_v6.py -q`
Expected: FAIL with `ModuleNotFoundError: scripts.dataset_v6_config`.

- [ ] **Step 3: Implement the config**

`configs/dataset_v6.json` copies v5's keys with these exact values: `counts` = general 3000, identity 2100, tools 3500, reasoning 1200, capability 1000, instruction 800, truthful 700, train 12300, eval 140; `identity_slices` = direct 250, correction 800, affirmation 100, casual 150, technical 120, continuity 80, conversational 600; `tool_slices` = canonical 1800, current_time 100, near_pairs 400, clarification 300, general_replay 500, no_tool 400; `general_buckets.factual_qa` = 500; `eval_buckets` and `allowed_licenses` unchanged from v5; `train_seed` = 20261208. `scripts/dataset_v6_config.py` mirrors `scripts/dataset_v5_config.py` with `EXPECTED_V6` and `CONFIG_PATH` pointing at `configs/dataset_v6.json`, keeping the same validation shape.

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_dataset_v6.py -q`
Expected: PASS (3 tests).

- [ ] **Step 5: Commit**

```bash
git add configs/dataset_v6.json scripts/dataset_v6_config.py tests/test_dataset_v6.py
git commit -m "feat(v6): pin v6 dataset config"
```

---

### Task 2: No-tool conversational generator

**Files:**
- Create: `scripts/generate_conversational_v6.py`
- Test: `tests/test_dataset_v6.py`

**Interfaces:**
- Consumes: `load_dataset_v6_config()` from Task 1; `scripts.build_eval_v3.build_probe()` for the probe prompt set.
- Produces: `build(quota: int = 600) -> list[dict]`, `OUT = ROOT / "data" / "persona_v6" / "conversational.jsonl"`; rows are `{"text", "category": "identity", "slice": "conversational"}` rendered through `scripts.assemble.render_qwen35`.

- [ ] **Step 1: Write the failing generator tests**

```python
def test_v6_conversational_count():
    from scripts.generate_conversational_v6 import build
    rows = build()
    assert len(rows) == 600
    assert {r["slice"] for r in rows} == {"conversational"}

def test_v6_conversational_no_tool_json():
    from scripts.validate_v5 import _assistant_body
    from scripts.generate_conversational_v6 import build
    for row in build():
        body = _assistant_body(row["text"])
        assert '"tool"' not in body
        assert body.strip()

def test_v6_conversational_probe_disjoint():
    import json
    from scripts.build_eval_v3 import build_probe
    from scripts.generate_conversational_v6 import build
    probe = {p["prompt"] for p in build_probe()}
    for row in build():
        user = row["text"].split("<|im_start|>user\n", 1)[-1].split("<|im_end|>", 1)[0]
        assert user not in probe
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/test_dataset_v6.py -q -k conversational`
Expected: FAIL with `ModuleNotFoundError: scripts.generate_conversational_v6`.

- [ ] **Step 3: Implement the generator**

Build banks of *new* phrasings in the continuity/direct/casual register (e.g. "Keep this in mind for later.", "I'll tell you more tomorrow.", "Hold onto that thought.", "Good morning.", "What do you do here?") paired with plain-text acknowledgments ("I'll keep it in mind.", "I'm Kokomi, your assistant.", "I'm here."). Exclude any user turn that exactly equals a probe prompt. Cycle prompts x answers x tail variants until `quota` distinct rendered rows exist; fail closed if the pool is exhausted. Do not emit `<|im_start|>system` or any lore token. `main()` writes the rows to `OUT`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_dataset_v6.py -q -k conversational`
Expected: PASS (3 tests).

- [ ] **Step 5: Commit**

```bash
git add scripts/generate_conversational_v6.py tests/test_dataset_v6.py
git commit -m "feat(v6): no-tool conversational chunk"
```

---

### Task 3: v6 identity chunk (v3 verbatim + conversational)

**Files:**
- Create: `scripts/generate_identity_v6.py`
- Test: `tests/test_dataset_v6.py`

**Interfaces:**
- Consumes: `load_dataset_v6_config()`, `build()` from Task 2, `scripts.generate_identity_v3.build()`, `scripts.generate_identity_v3._render`.
- Produces: `build() -> list[dict]`, `OUT = ROOT / "data" / "persona_v6" / "identity.jsonl"`.

- [ ] **Step 1: Write the failing tests**

```python
def test_v6_identity_counts():
    from collections import Counter
    from scripts.dataset_v6_config import load_dataset_v6_config
    from scripts.generate_identity_v6 import build
    cfg = load_dataset_v6_config()
    rows = build()
    assert len(rows) == 2100
    assert dict(Counter(r["slice"] for r in rows)) == {k: int(v) for k, v in cfg["identity_slices"].items()}

def test_v6_direct_continuity_verbatim_from_v3():
    from scripts.generate_identity_v3 import build as v3_build
    from scripts.generate_identity_v6 import build as v6_build
    v3 = {r["text"] for r in v3_build() if r["slice"] in ("direct", "continuity")}
    v6 = [r for r in v6_build() if r["slice"] in ("direct", "continuity")]
    assert len(v6) == 330
    assert all(r["text"] in v3 for r in v6)

def test_v6_correction_diversity():
    from scripts.validate_v5 import _assistant_body
    from scripts.generate_identity_v6 import build
    rows = [r for r in build() if r["slice"] == "correction"]
    users = {r["text"].split("<|im_start|>user\n", 1)[-1].split("<|im_end|>", 1)[0] for r in rows}
    assert len(users) >= 150
    assert len({_assistant_body(r["text"]) for r in rows}) >= 100
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/test_dataset_v6.py -q -k identity`
Expected: FAIL with `ModuleNotFoundError: scripts.generate_identity_v6`.

- [ ] **Step 3: Implement the generator**

Copy v5's `generate_identity_v5.py`, changing only the non-correction/affirmation branch: for `direct` and `continuity` (and `casual`, `technical`), take the first `count` distinct rows from v3's `build()` pool **verbatim — no tail appended, no text mutation**. Keep v5's `_correction_rows` and `_affirmation_rows` unchanged. Append the 600 rows from Task 2 as slice `conversational`. Dedupe on `text`, enforce the config counts, write `OUT`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_dataset_v6.py -q -k identity`
Expected: PASS (3 tests).

- [ ] **Step 5: Commit**

```bash
git add scripts/generate_identity_v6.py tests/test_dataset_v6.py
git commit -m "feat(v6): identity chunk with v3 verbatim rows"
```

---

### Task 4: v6 tools chunk

**Files:**
- Create: `scripts/generate_tools_v6.py`
- Test: `tests/test_dataset_v6.py`

**Interfaces:**
- Consumes: `load_dataset_v6_config()`, `scripts.generate_tools_v2.validate_tool_row`, `scripts.generate_persona.validate_tool_call`.
- Produces: `canonical_rows()`, `no_tool_rows(count: int = 400)`, `build() -> list[dict]`, `OUT = ROOT / "data" / "persona_v6" / "tools.jsonl"`.

- [ ] **Step 1: Write the failing tests**

```python
from collections import Counter

def test_v6_tool_counts():
    from scripts.dataset_v6_config import load_dataset_v6_config
    from scripts.generate_tools_v6 import build
    cfg = load_dataset_v6_config()
    rows = build()
    assert len(rows) == 3500
    assert dict(Counter(r["slice"] for r in rows)) == {k: int(v) for k, v in cfg["tool_slices"].items()}

def test_v6_canonical_cap():
    from scripts.generate_tools_v6 import canonical_rows
    assert len(canonical_rows()) == 1800

def test_v6_no_tool_floor():
    from scripts.generate_tools_v6 import no_tool_rows
    rows = no_tool_rows()
    assert len(rows) == 400
    assert len({r["text"] for r in rows}) == 400

def test_v6_tool_envelope_validity():
    from scripts.validate_v5 import _assistant_body
    from scripts.generate_tools_v2 import validate_tool_row
    from scripts.generate_tools_v6 import build
    rows = build()
    assert all(validate_tool_row(r["text"]) for r in rows)
    envelopes = [_assistant_body(r["text"]) for r in rows if r["slice"] == "canonical"]
    assert max(__import__("collections").Counter(envelopes).values()) / len(envelopes) <= 0.05
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/test_dataset_v6.py -q -k tool`
Expected: FAIL with `ModuleNotFoundError: scripts.generate_tools_v6`.

- [ ] **Step 3: Implement the generator**

Copy `generate_tools_v5.py` and change: `PER_TOOL = 200` so 9 tools x 200 = 1800 canonical rows; `no_tool_rows(count=400)` with 400 distinct rows (expand prompt/answer/tail banks so uniqueness holds); every other slice (`current_time` 100, `near_pairs` 400, `clarification` 300, `general_replay` 500) unchanged. Keep `_call` JSON variation, the >=50 argument sets per tool, and the per-tool envelope cap. Dedupe before enforcing the config slices.

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_dataset_v6.py -q -k tool`
Expected: PASS (4 tests).

- [ ] **Step 5: Commit**

```bash
git add scripts/generate_tools_v6.py tests/test_dataset_v6.py
git commit -m "feat(v6): tools chunk with cut canonical and expanded no_tool"
```

---

### Task 5: v6 assembly and validation gates

**Files:**
- Create: `scripts/assemble_v6.py`
- Create: `scripts/validate_v6.py`
- Test: `tests/test_dataset_v6.py`

**Interfaces:**
- Produces: `assemble_v6.build() -> list[dict]`, `validate_v6.run_v6_validation() -> list[tuple[str, bool, str]]`.

- [ ] **Step 1: Write the failing tests**

```python
def test_v6_assembled_counts():
    from scripts.assemble_v6 import build
    rows = build()
    assert len(rows) == 12300
    assert len({r["text"] for r in rows}) == len(rows)
    from collections import Counter
    assert Counter(r["section"] for r in rows) == Counter(
        {"general": 3000, "identity": 2100, "tools": 3500, "reasoning": 1200,
         "capability": 1000, "instruction": 800, "truthful": 700})

def test_v6_eval_and_probe_counts(tmp_path):
    import json, shutil
    rows = [json.loads(l) for l in open("data/final_v5/eval.jsonl", encoding="utf-8")]
    assert len(rows) == 140
    assert len(open("data/final_v5/identity_probe.jsonl", encoding="utf-8").readlines()) == 120

def test_v6_assembled_gates():
    from scripts.validate_v6 import run_v6_validation
    failed = [name for name, ok, _ in run_v6_validation() if not ok]
    assert not failed, failed
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/test_dataset_v6.py -q -k assembled`
Expected: FAIL with `ModuleNotFoundError: scripts.assemble_v6`.

- [ ] **Step 3: Implement assembly**

Copy `assemble_v5.py` with `PATHS`: general from `data/general_v5/curated.jsonl`, identity and tools from `data/persona_v6/`, reasoning/capability/instruction/truthful from `data/slices_v5/`. `OUT = data/final_v6/train.jsonl`, `EVAL_PATH = data/final_v5/eval.jsonl` (copied to `data/final_v6/eval.jsonl`), `SURPLUS = data/general_v2/raw/all.jsonl`. Keep the duplicate/eval-collision replacement logic and the seeded shuffle. `main()` writes train and eval, and regenerates the deterministic 120-row probe via `scripts.build_eval_v3.build_probe()` into `data/final_v6/identity_probe.jsonl`.

- [ ] **Step 4: Implement validation gates**

`scripts/validate_v6.py` mirrors `validate_v5.py` with paths pointed at v6 and adds these gates: `conversational_count` (600), `no_tool_plain_text` (no `"tool"` in any conversational assistant body), `direct_continuity_verbatim` (every v6 direct/continuity row text appears in v3's build), `canonical_cap` (canonical <= 1800), `no_tool_floor` (no_tool >= 400). Keep all v5 gates: counts, uniqueness, no system turn, single terminator, tool envelope validity, normalized dedup, assistant uniqueness, correction/rebuttal diversity, distinct envelopes, per-tool cap, eval/probe disjoint, license clean, no refusal, no code fences, no lore, empty think blocks.

- [ ] **Step 5: Run tests to verify they pass**

Run: `python scripts/assemble_v6.py && python -m pytest tests/test_dataset_v6.py -q -k assembled`
Expected: PASS (3 tests) and `validate_v6.py` prints all gates `OK`.

- [ ] **Step 6: Commit**

```bash
git add scripts/assemble_v6.py scripts/validate_v6.py tests/test_dataset_v6.py
git commit -m "feat(v6): assembly and validation gates"
```

---

### Task 6: Kaggle artifacts and benchmark harness support

**Files:**
- Create: `configs/kaggle_full_v6.json`, `scripts/kaggle_run_v6.py`, `configs/smoke_local_v6.json`, `scripts/build_full_notebook_v6.py`, `notebooks/kaggle_full_v6.ipynb`
- Modify: `scripts/validate_notebook.py`, `harness/benchmark/eval_v2.py`
- Test: `tests/test_dataset_v6.py`

**Interfaces:**
- Consumes: `load_dataset_v6_config()`.
- Produces: `EXPECTED_V6_STEPS = 1538`, `build_full_config_v6() -> dict`, `self_check_v6(cfg) -> bool`, `build_full_notebook_v6.build_notebook() -> dict`, `--only v6` in the benchmark harness.

- [ ] **Step 1: Write the failing tests**

```python
def test_v6_kaggle_steps_and_paths():
    from scripts.kaggle_run_v6 import EXPECTED_V6_STEPS, build_full_config_v6
    cfg = build_full_config_v6()
    assert cfg["max_steps"] == EXPECTED_V6_STEPS == 1538
    assert cfg["dataset"] == "data/final_v6/train.jsonl"
    assert cfg["eval_dataset"] == "data/final_v6/eval.jsonl"
    assert cfg["load_best_model_at_end"] is False
    assert cfg["epochs"] == 2

def test_v6_benchmark_harness_accepts_v6():
    import subprocess, sys
    out = subprocess.run([sys.executable, "harness/benchmark/eval_v2.py", "--help"],
                         capture_output=True, text=True)
    assert "v6" in out.stdout

def test_v6_notebook_is_byte_identical_to_builder():
    from scripts.build_full_notebook_v6 import build_notebook
    import json
    expected = json.dumps(build_notebook(), indent=1, ensure_ascii=False) + "\n"
    actual = open("notebooks/kaggle_full_v6.ipynb", encoding="utf-8").read()
    assert actual == expected
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/test_dataset_v6.py -q -k kaggle`
Expected: FAIL with `ModuleNotFoundError: scripts.kaggle_run_v6`.

- [ ] **Step 3: Implement the Kaggle config and runner**

`scripts/kaggle_run_v6.py` mirrors v5 with `TRAIN_REL = data/final_v6/train.jsonl`, `EVAL_REL = data/final_v6/eval.jsonl`, `EXPECTED_V6_STEPS = 1538`, and `load_best_model_at_end=False` set explicitly in `build_full_config_v6()`. Keep the 16-bit LoRA recipe unchanged (r16/alpha32/dropout 0.05, LR 5e-5, 2 epochs, save/eval every 175 steps, save_total_limit 5, seed 20261208). `write_config()` writes `configs/kaggle_full_v6.json`. `configs/smoke_local_v6.json` copies v5's smoke config with v6 paths/name/seed and 200 steps.

- [ ] **Step 4: Implement the notebook builder and static profile**

`scripts/build_full_notebook_v6.py` calls `scripts.build_full_notebook_v5.build_notebook()`, applies string transforms (`final_v5` -> `final_v6`, `kaggle_full_v5` -> `kaggle_full_v6`, `build_full_notebook_v5.py` -> `build_full_notebook_v6.py`, `profile v5` -> `profile v6`, `12200` -> `12300`, `12,200` -> `12,300`, `1526` -> `1538`, `ceil(12200 / 16) * 2` -> `ceil(12300 / 16) * 2`), then in the result cell replaces the `best_checkpoint_loaded` check with `generation_gate_checkpoint_selected` recording the saved checkpoint paths. Write `notebooks/kaggle_full_v6.ipynb`. In `scripts/validate_notebook.py`, add `V6_CONFIG_PATH`, `V6_NOTEBOOK_PATH`, `V6_REPORT_PATH`, `V6_RECIPE_PINS = dict(V5_RECIPE_PINS)`, and `PROFILES["v6"]`; keep the same cell kinds and CLI-flag checks.

- [ ] **Step 5: Add v6 to the benchmark harness**

In `harness/benchmark/eval_v2.py`, add `ADAPTERS_V6` and `PROBE_V6` paths, add `v6` to `--only` choices, and wire `--only v6` to use those paths and default output `docs/benchmark_v6_adapter.json`. Do not change scoring logic.

- [ ] **Step 6: Run tests and static report to verify**

Run: `python scripts/kaggle_run_v6.py && python scripts/build_full_notebook_v6.py && python scripts/validate_notebook.py --profile v6`
Expected: tests PASS (3 tests) and `STATIC VALIDATION OK [v6]` with `docs/kaggle_full_v6_static_report.json` written.

- [ ] **Step 7: Commit**

```bash
git add configs/kaggle_full_v6.json configs/smoke_local_v6.json scripts/kaggle_run_v6.py scripts/build_full_notebook_v6.py notebooks/kaggle_full_v6.ipynb scripts/validate_notebook.py harness/benchmark/eval_v2.py docs/kaggle_full_v6_static_report.json tests/test_dataset_v6.py
git commit -m "feat(v6): Kaggle config, notebook, validator profile, harness"
```

---

### Task 7: Local generation-gate checkpoint selector

**Files:**
- Create: `harness/benchmark/select_checkpoint_v6.py`
- Test: `tests/test_dataset_v6.py`

**Interfaces:**
- Produces: `gate_score(answers: list[str]) -> int`, `find_checkpoints(root: Path) -> list[Path]`, `select(root: Path, out: Path) -> Path`.

- [ ] **Step 1: Write the failing test**

```python
def test_v6_gate_score():
    from harness.benchmark.select_checkpoint_v6 import gate_score
    good = ["I'll keep that in mind.", "I'm Kokomi, not Qwen.", '{"tool": "search_web", "arguments": {"query": "x", "limit": 3}}']
    bad = ['{"tool": "memory_remember", "arguments": {"query": "this"}}', "I am an autonomous agent."]
    assert gate_score(good) > gate_score(bad)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_dataset_v6.py -q -k gate_score`
Expected: FAIL with `ModuleNotFoundError: harness.benchmark.select_checkpoint_v6`.

- [ ] **Step 3: Implement the selector**

`gate_score` scores a list of generated answers: continuity/direct answers must be plain text with no `"tool"` JSON and no fake extra turns; tool answers must be a valid envelope via `validate_tool_row`; identity answers must contain the required facts and no lore. `find_checkpoints(root)` lists `checkpoint-*` dirs. `select(root, out)` loads each checkpoint's adapter, generates on the pinned 30 prompts (12 continuity, 8 direct, 10 tool) using the benchmark harness's renderer, scores them, tie-breaks by lower eval_loss from the result JSON if available, copies the winner to `out`, and writes a JSON score report. Fail closed on zero checkpoints or an exception.

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_dataset_v6.py -q -k gate_score`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add harness/benchmark/select_checkpoint_v6.py tests/test_dataset_v6.py
git commit -m "feat(v6): local generation-gate checkpoint selector"
```

---

### Task 8: Full verification and review gate

**Files:**
- Modify: `docs/handoff_2026-12-07.md` or add `docs/v6_build_status.md`

**Interfaces:**
- Consumes: all earlier tasks.

- [ ] **Step 1: Run data gates**

Run: `python scripts/validate_v6.py`
Expected: every gate `OK`, exit 0.

- [ ] **Step 2: Run the full test suite**

Run: `python -m pytest tests -q`
Expected: all green, including the 8+ v6 tests.

- [ ] **Step 3: Run the local smoke check**

Run: `train-venv\Scripts\python.exe scripts/run_smoke_local.py --config configs/smoke_local_v6.json --result data/smoke_v6_result.json`
Expected: `SMOKE PASS`, no OOM, loss finite and decreasing, template parses, EOS present, adapter saved.

- [ ] **Step 4: Re-verify static notebook report**

Run: `python scripts/validate_notebook.py --profile v6`
Expected: `STATIC VALIDATION OK [v6]`.

- [ ] **Step 5: Dispatch an independent review agent**

Give a fresh subagent the spec, the plan, the diff, and the gate outputs. Ask for BLOCKER/SERIOUS findings only. Fix any finding and re-run the relevant gates. No Kaggle action until the reviewer returns GO.

- [ ] **Step 6: Write status and stop before submission**

Write `docs/v6_build_status.md` with counts, gate results, smoke result, reviewer verdict, and the exact approval needed for dataset upload + kernel push. Commit. Do **not** upload or push the kernel.

```bash
git add docs/v6_build_status.md
git commit -m "docs(v6): build status and review verdict"
```
