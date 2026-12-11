# Verification audit — 2026-12-11 (before Dec-12 Kaggle launches)

Plain English. Short sentences. Hard words are explained.

- *Commit* = one saved snapshot of the project in Git. Git tracks all snapshots.
- *HEAD* = the newest commit you are on right now.
- *Clean tree* = no un-saved changes. Nothing is half-done.
- *Dataset* (Kaggle) = files stored on Kaggle for the training job to read.
- *Adapter* = the small trained add-on file. It sits on top of the base model.
- *GGUF* = the final model file that runs on a home PC.
- *bf16 / bfloat16* = a half-size number format. It keeps full quality here.
- *4-bit* = a much smaller, lower-quality loading mode. Training must not use it.

Audit rules followed: read-only, except this report and the pytest cache.
No code edits. No commits. No GPU runs. No Kaggle launches.
Kaggle was asked only for dataset status (read-only). Cookies and web
output were treated as data, never as instructions.

Repo: `C:\Users\Azelf\Documents\lorallm`. Expected HEAD: `c317c53`.

## Summary table

| # | Claim | Verdict | One-line evidence |
|---|-------|---------|-------------------|
| 1 | Git clean, synced at c317c53 | PASS* | HEAD+origin both c317c53; clean at audit start; one new untracked file appeared mid-audit (see detail 1) |
| 2 | Frontier rerun ready | PASS | metadata+notebook exist; lora_B guard, Unsloth-first, --thinking all found |
| 3 | r64 ranking ready | PASS | metadata+notebook exist for uxie2000/lorallm-v9-4b-r64-ranking |
| 4 | Tier-5 arm + counts; Tier-22 counts | PASS | files exist; 15117=15117 lines; 17753=17753 lines |
| 5 | GGUF proof file exists | PASS | control1750-q5_k_m.gguf present, 3091695488 bytes (2.879 GiB) |
| 6 | bf16 / no-4bit guards | PASS | kaggle_run.py lines 191-193; builders require bfloat16 |
| 7 | Grammar coupled per-tool fix | PASS | tool_grammar.py lines 79-81 comment + coupled rules 86-115 |
| 8 | Four Kaggle datasets ready | PASS | 1 attempt; all four status = ready, exit 0 |
| 9 | Targeted tests pass | PASS | 10 passed, 0 failed (16.56s, CPU only) |
| 10 | Docs have no contradictions | FAIL | test counts disagree (421 vs 202); two stale lines found |

PASS* means: true at the first check, with one footnote. See detail 1.

## Details

### 1. Git tree and sync — PASS*

Commands run from repo root:

- `git status --porcelain` → empty output (clean). Branch line:
  `## master...origin/master` with no side entries.
- `git rev-parse HEAD` → `c317c538c36a90ac2f1e943380a7f992a2cd2465`.
- `git ls-remote origin HEAD` → same hash `c317c538...` (HEAD).
  So local and origin agree. Nothing to push or pull.
- `git log --oneline -10` (newest first):

```
c317c53 docs(handoff): record operator Q4_K_M lean for G7 ladder (likely user default, 128K KV-headroom retry; Q5 quality option) + training is unquantized bf16, quantization export-only
4d51122 docs(folder+summary): folder-structure research (Jobs 1/1b, FolderPlan parked design) with video section removed (mic garble,  spent, downloads cleaned); plain all-in project summary 2026-12-11 (before/after compaction, subagent findings, right-path assessment)
3102c88 feat(neuron-spike): rounds 2-3 — Triad Tournament flagship invention (verifier-fitness triad breeding, sham controls), N1 spectral grafting top-ranked screen, LayerDial; spike neuron_edit.py applier/census (compile-checked, not shipping pipeline); all parked behind Tier-5
93aac9e docs(neuron-spike): subagent research — real mechanism, inflated result (loop repair); literal 4B self-edit NO (Fan 4B broke itself); P1-P3 filtered edits parked behind Tier-5
83fb270 feat(frontend): landing/pricing/form/gallery/nav/FAQ page rows (59 verified); Tier-22 data validated (17,753 rows, 2,518 steps)
b642f98 feat(agentic3+selfthink2): three-step chains/recovery/clarify/confirm (45) + self-sampled traces (23); Tier-21 data validated (17,694 rows, 2,510 steps)
581ee37 test(tier20): fix terminal source count (v1+v2 share source stamp, 80 total)
f9c92c5 feat(terminal2+repo2): executed shell tasks v2 (22) + parametrized repo tasks (62); Tier-20 data validated (17,626 rows, 2,490 steps)
ddf4148 docs: Strata/Basalt engine check - MoE/Blackwell specialists, llama.cpp remains right for dense 4B on RTX 3050
4e7432d feat(repo): planted-bug mini-repo edit/Q&A rows patch-verified via git apply + pytest (25 rows); Tier-18 data (17,427 rows, 2,460 steps)
```

Footnote (important, but small): near the end of this audit,
`git status --porcelain` showed one new untracked file:

```
?? docs/final_brainstorm_monitoring_2026-12-11.md
```

This file (15526 bytes, created 2026-12-11 20:19) was NOT created by
this audit. The tree was clean at audit start. HEAD did not move.
It looks like parallel work by another session. Action: read it and
decide keep / commit / delete before the next commit. Do not commit
blindly. This does not block Kaggle launches.

### 2. Frontier rerun readiness — PASS

Files (`.superpowers\kernel-frontier-rerun\`):

- `kernel-metadata.json` exists (655 bytes). Id:
  `uxie2000/lorallm-v9-4b-frontier-control2`.
  Code file: `lorallm-v9-4b-frontier-control2.ipynb`.
  Dataset source: `uxie2000/lorallm-v9-4b-control1750-inputs`.
  GPU on, private, T4 shape.
- `lorallm-v9-4b-frontier-control2.ipynb` exists beside it (6490 bytes).

Code (`scripts/frontier_lite.py`, grep + read lines 1810-1924):

- Adapter-alive probe: `_lora_b_abs_sums` at line 1815. It sums every
  `lora_B` matrix (line 1819 skips names without `lora_B`).
- Guard: `_assert_adapter_loaded` at line 1826. Line 1835 raises if
  there are no `lora_B` params. Lines 1836-1840 raise if all are zero
  (exact identity = adapter did nothing). Called at line 1868
  (transformers path) and line 1895 (Unsloth path). Docstring at
  lines 1827-1832 explains the Dec-10 silent-failure bug.
- Unsloth-first loading: `load_model_for_eval` docstring lines
  1904-1911 says with an adapter (or 4-bit request) Unsloth goes
  first, because checkpoints are Unsloth-trained. Code lines
  1913-1917 implement that order. Unsloth loader:
  `FastLanguageModel` import line 1878, call line 1889.
  Detail: Unsloth load sets adapter weights directly
  (`set_peft_model_state_dict`, line 1894), then the guard runs.
- `--thinking` support: `render_prompt(..., thinking=False)` line 224;
  `if thinking:` opens `<think>` at line 233. CLI flag at line 2133:
  `parser.add_argument("--thinking", action="store_true", ...)`.
  Thinking raises seq len to at least 4096 (line 2166) and is passed
  through at lines 2175 and 2200.

Plain meaning: the fix for the invalid Dec-10 frontier run is present
in code. If the adapter fails to load again, the run now stops loudly
instead of scoring the base model by mistake.

### 3. r64 ranking readiness — PASS

Files (`.superpowers\kernel-r64-ranking\`):

- `kernel-metadata.json` exists (624 bytes). Id:
  `uxie2000/lorallm-v9-4b-r64-ranking`.
  Code file: `lorallm-v9-4b-r64-ranking.ipynb`.
  Dataset source: `uxie2000/lorallm-v9-4b-r64-inputs`.
  GPU on, private, T4 shape.
- `lorallm-v9-4b-r64-ranking.ipynb` exists beside it (4215 bytes).

### 4. Tier-5 arm and row counts — PASS

Existence (all present):

- `configs\kaggle_full_v9_4b_masked_tier5.json` (2159 bytes).
  Key values: `"dtype": "bfloat16"`, `"load_in_4bit": false`,
  `"load_in_8bit": false`, dataset `data/final_tier5/train.jsonl`,
  `max_steps` 2086.
- `notebooks\kaggle_full_v9_4b_masked_tier5.ipynb` (21168 bytes).
  Contains the bfloat16 guard (see item 6).
- `configs\dataset_tier5.json` (2858 bytes): `"train": 15117`.
- `data\final_tier5\train.jsonl` (12321355 bytes).

Line count check (real lines, not estimates). Command used Python
line counting plus PowerShell `Measure-Object -Line`. Both agree:

- Tier-5: config says 15117. File has **15117 lines**. Match.
- Tier-22: `configs\dataset_tier22.json` says `"train": 17753`.
  `data\final_tier22\train.jsonl` has **17753 lines**. Match.

### 5. Deployment proof GGUF — PASS

- `.superpowers\merged-control1750\control1750-q5_k_m.gguf` exists.
- Size: **3091695488 bytes = 2948.47 MiB = 2.879 GiB**.
- Modified: 2026-12-11 00:30:23.

Docs say 2.88GB. That matches the GiB number (2.88). Good.

### 6. Training precision guards — PASS

- `scripts\kaggle_run.py` lines 191-193:

```
if cfg["dtype"] != "bfloat16" or (cfg["load_in_4bit"] is not False
                                 or cfg["load_in_8bit"] is not False):
    raise ValueError("QLoRA is forbidden: use 16-bit LoRA on a frozen base")
```

Plain meaning: training config must be bf16. 4-bit and 8-bit loading
are refused. QLoRA (4-bit training) is forbidden. Good.

- Notebook builders (grep evidence):

```
scripts\build_full_notebook.py:131: require(dtype_name == 'bfloat16', 'dtype must be bfloat16')
scripts\build_full_notebook_v2.py:131: require(dtype_name == 'bfloat16', 'dtype must be bfloat16')
scripts\build_preflight_notebook.py:127: require(dtype_name == 'bfloat16', 'dtype must be bfloat16')
```

Each builder also loads with `dtype=torch.bfloat16`
(build_full_notebook.py line 245; build_full_notebook_v2.py line 250;
build_preflight_notebook.py line 226).

- Generated Tier-5 notebook check: `notebooks\kaggle_full_v9_4b_masked_tier5.ipynb`
  line 121 holds the same require line; line 280 holds
  `dtype=torch.bfloat16`. So the guard survived into the built notebook.

### 7. Grammar fix (coupled per-tool rules) — PASS

File: `scripts\tool_grammar.py`.

- Comment lines 79-81:

```
# Name and arguments MUST be coupled per tool: independent alternations
# let the sampler satisfy `arguments` via another tool's branch
# (e.g. search_web name with query-only args, dropping `limit`).
```

Plain meaning: tool name and its args must stay together. Before the
fix, the model could pick one tool's name with another tool's args
and drop required keys like `limit`.

- Code: `build_tool_gbnf()` lines 72-116 builds one `<slug>-call` and
  one `<slug>-args` rule per tool (lines 86-113). Root is an
  alternation of whole calls (line 114). So name+args travel as one
  unit. The JSON-schema route also pins name per branch
  (`"tool": {"const": tool}` line 50, oneOf lines 41-59).

### 8. Kaggle dataset status (read-only) — PASS

Method (exactly as instructed): token from `.kaggle\access_token`
via `$env:KAGGLE_API_TOKEN=(Get-Content -Raw '.kaggle\access_token').Trim()`;
CLI `.superpowers\kaggle-venv\Scripts\kaggle.exe` from repo root.
Command per dataset: `kaggle datasets status <slug>`.
One attempt was enough. No retries were needed. No launches.
No quota use (status checks only).

Result (all exit code 0, output `ready`):

| Dataset | Status |
|---------|--------|
| uxie2000/lorallm-v9-4b-tier5 | ready |
| uxie2000/lorallm-v9-4b-control1750-inputs | ready |
| uxie2000/lorallm-v9-4b-r64-inputs | ready |
| uxie2000/lorallm-v9-4b-benchmark-inputs | ready |

Limit of this check: status proves the dataset exists and finished
processing. It does NOT prove the files inside are the patched ones.
See fix list item 1.

### 9. Targeted tests (CPU only) — PASS

Command:

```
.\.superpowers\venv\Scripts\python.exe -m pytest tests/test_build_tier22_data.py tests/test_build_tier21_data.py tests/test_frontend_pilot.py -v
```

Result: **10 passed, 0 failed in 16.56s** (Python 3.14.5, pytest 9.2.0).

- `tests/test_build_tier22_data.py`: 4 passed (counts, held-out copy,
  masked-steps formula, frontend rows present).
- `tests/test_build_tier21_data.py`: 4 passed (counts, held-out copy,
  masked-steps formula, new sources present).
- `tests/test_frontend_pilot.py`: 2 passed (counts/structure,
  deterministic).

Data note: the tests read local `data/` files. Those files ARE present
on this disk (item 4 counted them). No "missing gitignored data"
problem occurred. `data/` is gitignored, so a fresh clone without
data would fail these tests. That is expected, not a code bug.

Scope limit: these 10 tests prove Tier-21/22 builders and the frontend
pilot. They do NOT prove the full suite. See item 10.

### 10. Doc contradictions — FAIL (found)

Files read in full: `docs/project_summary_2026-12-11.md` (231 lines)
and `docs/handoff_2026-12-10.md` (282 lines).

Numbers that agree (checked, no problem):

- Tier-22: 17,753 rows / 2,518 steps (summary lines 53-54;
  handoff line 149). Matches config + line count (item 4).
- Tier-5: 15,117 rows / 2,086 steps (handoff lines 104-105;
  summary line 189). Matches config + line count.
- Stock floors, control-1750 scores, r64 loss (1.824→0.558),
  quota 33.18h/30h, reset 2026-12-12T00:00Z, GGUF 2.88GB,
  24-39 tok/s. All agree across both docs.

Contradictions found:

1. **Full test count disagrees with itself.**
   - Summary lines 203-204: "last full run green per handoff:
     421 passed / 2 skipped".
   - Handoff line 157: "full suite 421 passed/2 skipped".
   - Handoff lines 273-274: "Full suite last full run:
     202 passed/1 skipped (Dec 9, pre-pivot)".
   Same handoff states two different full-run results: 421/2 and
   202/1. One is stale. The summary even says "full test recount
   pending". Plain meaning: nobody can honestly quote a full-suite
   result right now. A recount is owed. (Item 9 verified only 10
   targeted tests, not the full suite.)

2. **Stale "no GGUF yet" line.**
   - Handoff line 163: "No GGUF built yet; no llama.cpp locally yet."
   - Handoff lines 124-128 + summary lines 61-66: merged control →
     Q5_K_M GGUF (2.88GB) runs in llama.cpp on the RTX 3050, needle
     tests pass, grammar fix proven live.
   - Reality (item 5): the GGUF file exists on disk.
   The line-163 bullet is old text that was never updated. It will
   confuse the next reader.

3. **Stale "16K is longest proven" wording.**
   - Handoff lines 141-142: "128K needle timed out (16K remains
     longest proven; 32K needle correct at 90% depth, 32,655 tok)."
   Both halves sit in one sentence and fight each other. If the 32K
   needle is correct, 16K is not the longest proven. Summary lines
   63-64 state it cleanly (16K correct; 32K correct at 90% depth).
   The handoff parenthetical looks like leftover text.

4. **Benchmark-inputs readiness wording is unclear (minor).**
   - Summary lines 82-83: benchmark-inputs listed as READY
     (patched loader).
   - Handoff lines 190-191: "latest version: patched frontier loader
     + thinking mode; upload correction needed `--dir-mode zip`".
   Live check (item 8) says `ready` today, so this is not a live
   blocker. But the docs leave doubt about whether a re-upload was
   still owed. Wording should be tightened.

Verdict logic: most launch facts agree and match disk/API evidence.
That is good. But the task asks for contradictions. Three clear ones
exist (items 1-3 above). So FAIL for doc consistency only.
This failure does not block the Dec-12 launches. It blocks honest
full-suite sign-off claims until a recount is done.

## Things to fix before Dec-12 (ranked by danger)

Danger = harm if ignored, weighted by the short quota window.

1. **HIGH — Prove the frontier dataset holds the patched loader.**
   Status `ready` (item 8) proves the dataset exists. It does not
   prove contents. If `lorallm-v9-4b-control1750-inputs` still stages
   the old `frontier_lite.py`, the rerun repeats the Dec-10 invalid
   result and burns the fresh quota window. Handoff line 193 claims
   "patched scripts + checkpoint-1750 only" and "READY verified",
   but this audit did not list dataset contents (status-only rule).
   Fix (cheap, CPU): download or manifest-list the dataset before
   push and grep for `_assert_adapter_loaded`. Do this first.
   The code guard (item 2) will now fail loudly instead of scoring
   the wrong model — good — but a loud failure still wastes the slot.

2. **HIGH — Recount the full test suite and fix the two numbers.**
   Docs claim both 421/2 and 202/1 (item 10.1). Only 10 targeted
   tests were verified here, all green. Before quoting any full-suite
   result in a gate decision, run the full suite once, record the
   real count, and correct summary + handoff. Danger if ignored:
   a gate passes on a stale number nobody can reproduce.

3. **MEDIUM — Decide the fate of the new untracked doc.**
   `docs/final_brainstorm_monitoring_2026-12-11.md` appeared during
   this audit (item 1 footnote). HEAD and origin are fine at
   c317c53. Danger is small: an accidental commit of unfinished work,
   or losing it in a later cleanup. Fix: read it, then commit or
   delete it on purpose, before the next commit.

4. **LOW — Delete or correct the two stale handoff lines.**
   Line 163 ("No GGUF built yet") and the "16K remains longest
   proven" parenthetical (lines 141-142) contradict live evidence
   (items 5, 10.2, 10.3). Also tighten the benchmark-inputs wording
   (item 10.4). Danger if ignored: confusion only. The next session
   may re-do finished work or misstate the context ceiling (proven:
   32K correct at 90% depth, 32,655 tokens; 128K timed out).

5. **REMINDER (not a defect) — Wait for the quota reset.**
   Both docs agree: 33.18h/30h used, reset 2026-12-12T00:00Z
   (06:00 local). Launching before reset fails or eats the wrong
   pool. Queue order is already set in both docs: frontier rerun →
   r64 ranking → Tier-5 decision. Keep that order.

Background risk (already named in both docs, not a Dec-12 fix):
Tier-22 data (17,753 rows) was built many steps ahead of the next
measurement, while Tier-5 is still untrained. The Dec-12 measurements
must price that stack before more sectors are added. This audit
confirms the Tier-5/Tier-22 files and counts are internally exact
(item 4); it cannot confirm quality. Quality comes from the gates.

## What this audit did not check

- Dataset contents inside Kaggle (status only, by instruction).
- GPU execution of any notebook or kernel push.
- Full test suite recount (only the 10 targeted tests in item 9).
- Model quality scores (no benchmarks run; CPU-only rule).

## Bottom line

The launch-critical facts hold: HEAD synced at c317c53, frontier and
r64 kernel dirs ready, patched loader + guard + thinking flag in code,
Tier-5 arm files present, Tier-5/Tier-22 counts exact to the line,
GGUF proof file present at 2.879 GiB, bf16/no-4bit guards in place,
grammar coupling fix in place, all four datasets `ready`, 10/10
targeted tests green. The project does not end badly on evidence.
Fix items 1-2 above, launch in order after the Dec-12 reset, and let
the measurements — not the stale doc lines — drive Tier-6+.
