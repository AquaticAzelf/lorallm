# Kaggle preflight gate (Task 8)

The 20-step preflight failed in cell 1 after ~2 days queued (hard-coded input path).
Per the user's 2026-11-30 decision, the **full 2,073-step run was submitted directly**
with the upgraded dataset and input-path auto-discovery. Status: **QUEUED** at
`uxie2000/lorallm-2073-step-full-training-run`. No preflight resubmission is planned.

**Overall status: LOCAL GATES GREEN (83/83 tests, 9/9 checks); FULL RUN QUEUED ON
KAGGLE.** Both notebooks are byte-identical to their builders and pass static
validation. No further submission without explicit user approval.

Observed 2026-12-02: Kaggle mounts private datasets at
`/kaggle/input/datasets/uxie2000/lorallm-full` (and the equivalent
`/kaggle/input/datasets/uxie2000/lorallm-preflight`), not at
`/kaggle/input/<slug>`. The notebooks now search recursively.

## Kaggle datasets created (verified)

- `uxie2000/lorallm-preflight` — private; contains `configs/kaggle_preflight.json`,
  `configs/kaggle_full.json`, `scripts/qwen35_chat_template.jinja`,
  `data/final/train.jsonl`, `data/final/eval.jsonl` at the exact expected paths.
- `uxie2000/lorallm-full` — private; contains `configs/kaggle_full.json`,
  `scripts/qwen35_chat_template.jinja`, `data/final/train.jsonl`,
  `data/final/eval.jsonl`.

Both were created with the portable local Kaggle CLI in `.superpowers/kaggle-venv`
using the stored token; Kaggle auto-extracted the uploaded zip archives into the
paths above. Notebook staging (not submitted) is in
`.superpowers/kaggle-upload/kernel-preflight` and `kernel-full` with kernel ids
`uxie2000/lorallm-kaggle-preflight` and `uxie2000/lorallm-kaggle-full`.

## Submission log

- 2026-11-28: 20-step preflight notebook was pushed as
  `uxie2000/lorallm-20-step-kaggle-preflight` and reached `QUEUED`.
- 2026-11-28: user requested Azelf be specified as **he/him**. The queued kernel
  was **deleted** (Kaggle has no `cancel` command), both datasets were **deleted**,
  the persona identity bank was regenerated with he/him/his, train/eval were
  reassembled (11,050 / 100), all 80 tests and 9/9 validation checks re-passed,
  and both datasets were **recreated and verified** at the same exact paths.
- 2026-11-28: preflight notebook pushed again with the corrected he/him data as
  `uxie2000/lorallm-20-step-kaggle-preflight` (version 1 after deletion); status
  `KernelWorkerStatus.QUEUED`.
- 2026-11-30: after ~2 days queued, the kernel returned `KernelWorkerStatus.ERROR`.
  Log: cell 1 failed at 9.35s with `RuntimeError: PREFLIGHT FAIL: attached Kaggle
  dataset is missing configs/kaggle_preflight.json`. No training or GPU work ran.
- Investigation: `kaggle datasets files uxie2000/lorallm-preflight` lists
  `configs/kaggle_preflight.json`; a fresh download confirms the file at that path;
  `kaggle kernels pull -m` shows `dataset_sources: ["uxie2000/lorallm-preflight"]`;
  the downloaded kernel code still uses `/kaggle/input/lorallm-preflight`. So the
  dataset and metadata are correct, but the runtime path check failed. The exact
  mounted path is not visible in CLI logs; it must be discovered by printing
  `/kaggle/input` from inside the notebook. Do not guess a new hard-coded path.
- 2026-11-30: user decided to submit the **full run directly** with all upgrades.
  Both datasets were deleted/recreated with the upgraded data (train.jsonl now
  59,508,633 bytes); both notebooks were rebuilt with input-tree logging and config
  auto-discovery under `/kaggle/input`; kernel metadata id corrected to the
  title-derived slug. Pushed `uxie2000/lorallm-2073-step-full-training-run` version 1;
  status `KernelWorkerStatus.QUEUED`.
- 2026-12-02: the first full run failed at 10.7s — Kaggle mounted the dataset at
  `/kaggle/input/datasets/uxie2000/lorallm-full/...`, not `/kaggle/input/lorallm-full/...`.
  The log printed the full input tree, confirming this. Notebooks were fixed to
  search recursively with `rglob(CONFIG_REL)`, revalidated (85/85 tests, 9/9 checks,
  static OK), and the failed kernel was deleted and pushed again. Status **QUEUED**.
- 2026-12-03: the second full run failed at 152s in cell 7. The token-count check
  called `tokenizer(text, ...)` positionally; on Qwen3.5's vision processor this is
  the `images` argument, so the rendered chat was treated as an image and decoding
  failed. Fixed by counting with the underlying tokenizer
  (`getattr(tokenizer, "tokenizer", tokenizer)`), verified locally on all 11,050
  rows (max 4,287 tokens, 0 over the 8,192 ceiling). Revalidated 86/86 tests,
  9/9 checks, static OK. Not staged/submitted pending user approval.
- 2026-12-04: failed kernel deleted and corrected notebook pushed again as
  `uxie2000/lorallm-2073-step-full-training-run`; status **QUEUED**.
- Do not submit anything further without explicit user approval.

## Artifacts

- `configs/kaggle_preflight.json` — 20-step config derived byte-for-byte from
  the pinned `configs/kaggle_full.json`, changing only `name`, `max_steps`, and
  `warmup_steps`. Its 31 `required_translation_keys`, template, EOS, truncation
  pins, 16-bit LoRA settings, and full-run recipe (batch 2, grad accum 8, 1 GPU,
  3 epochs, 2073 steps) are unchanged.
- `notebooks/kaggle_preflight.ipynb` — the exact 20-step dry-run source intended
  for submission. Generated deterministically by
  `scripts/build_preflight_notebook.py`; `--check` fails on drift.
- `notebooks/kaggle_full.ipynb` — the **only submittable full-run artifact**.
  Kaggle queues notebooks, not `configs/kaggle_full.json`; the JSON config is a
  canonical spec and is never the thing submitted. Generated deterministically
  by `scripts/build_full_notebook.py`; `--check` fails on drift. Submission is
  forbidden while this notebook is absent or its static gate is not green.
- `scripts/validate_notebook.py` — local static validator with `preflight` and
  `full` profiles; writes `docs/kaggle_preflight_static_report.json (deleted in compression; regenerate via scripts/validate_notebook.py)` and
  `docs/kaggle_full_static_report.json` respectively.
- `scripts/check_input_layout.py` — local mirror of the notebook `INPUT_ROOT`.
- `scripts/run_smoke_local.py` — executable 200-step local smoke path; fails
  closed when `torch`/`unsloth` are absent.
- `docs/kaggle_preflight.md` — this gate/checklist.

Current digests (from the most recent static validation reports; re-run the
validators after any edit and record the new hashes):

| Notebook | SHA-256 | Report |
| --- | --- | --- |
| `notebooks/kaggle_preflight.ipynb` | `fe51d9e47c889c34f98075a6cf41898c28de1f7556c7a4bedf6ca4cc063013d3` | `docs/kaggle_preflight_static_report.json (deleted in compression; regenerate via scripts/validate_notebook.py)` |
| `notebooks/kaggle_full.ipynb` | `eea2f019a6d304fc2809cef0f4c1c0a5f443cdfced5a55a4eeba995eabc22340` | `docs/kaggle_full_static_report.json` |

Always read the exact hash from the report before queueing; the table above is
an audit record, not a substitute for a fresh `--check` + validation. Full
config keeps `warmup_steps=50`; the preflight uses the explicit parity exception
`warmup_steps=2` so warmup fits inside the 20-step dry run. The validator also
checks the pinned Qwen3.5 template SHA-256 locally
(`273d8e0e683b885071fb17e08d71e5f2a5ddfb5309756181681de4f5a1822d80`).

## Kaggle input dataset slugs and file layout

The notebooks default to these exact Kaggle input dataset slugs. `LORALLM_KAGGLE_INPUT`
can override them for a local dry run; `LORALLM_WORKDIR` overrides the working
directory. The attached dataset root must contain the files below at these
relative paths — the notebook config cell reads them relative to `INPUT_ROOT`.

- Preflight notebook `/kaggle/input/lorallm-preflight`:

```
/kaggle/input/lorallm-preflight/
├── configs/kaggle_preflight.json
├── configs/kaggle_full.json          # parity input, never submitted
├── scripts/qwen35_chat_template.jinja
├── data/final/train.jsonl
└── data/final/eval.jsonl             # attached but never copied or trained on
```

- Full-run notebook `/kaggle/input/lorallm-full`:

```
/kaggle/input/lorallm-full/
├── configs/kaggle_full.json
├── scripts/qwen35_chat_template.jinja
├── data/final/train.jsonl            # all 11050 rows
└── data/final/eval.jsonl             # all 100 held-out rows, evaluated only
```

The local mirror of that layout is checked by:

```
.superpowers/venv/Scripts/python.exe scripts/check_input_layout.py --profile preflight
.superpowers/venv/Scripts/python.exe scripts/check_input_layout.py --profile full
```

Both mirror the workspace root (or `LORALLM_KAGGLE_INPUT`) and fail with a
missing-file list; the same check is embedded in the static validator report as
`input_layout`.

## What the notebooks do

1. Read the pinned config from the attached Kaggle dataset, translate every
   custom key, and fail fast on any pinned-value drift.
2. Install Transformers v5 + Unsloth using only allowlisted pip/python flags.
3. Print `torch.cuda.get_device_name(0)` and `torch.cuda.is_bf16_supported()`;
   check `transformers.__version__` major 5.
4. Copy the pinned inputs **before** training. The preflight takes the config,
   template and first 20 train records; the full run takes the config, template
   and all train/eval records. The held-out eval set is never trained on.
5. Render records with the full pinned Qwen3.5 Jinja template, compare against
   the dataset's pre-rendered `text`, and check EOS `<|im_end|>`.
6. Load `huihui-ai/Huihui-Qwen3.5-2B-abliterated` in BF16 (never QLoRA) and
   attach a rank-16 LoRA adapter.
7. Run 20 steps (preflight) or 2073 steps (full run) with batch 2 / grad-accum 8,
   check loss finite and decreasing, save an adapter, and write a JSON result.
   The preflight tolerates its two loss log points; both derive `no_oom` from
   the actual execution state rather than a hardcoded `True`. The full run
   evaluates every 50 steps and loads the best checkpoint by held-out eval_loss.

## Operator checklist (all must be green on Kaggle before the full run)

| Check | Where recorded | Status |
| --- | --- | --- |
| GPU detected | notebook stdout + result JSON `gpu_name` | PENDING Kaggle run |
| BF16 flag recorded | notebook stdout + result JSON `bf16_supported` | PENDING Kaggle run |
| No OOM | result JSON `checks.no_oom` (derived from execution) | PENDING Kaggle run |
| Template parses and matches all records | result JSON `checks.template_parses` | PENDING Kaggle run |
| EOS present on every record | result JSON `checks.eos_present` | PENDING Kaggle run |
| Loss finite and decreasing | result JSON `checks.loss_finite`, `checks.loss_decreasing` | PENDING Kaggle run |
| Adapter saved | result JSON `checks.adapter_saved` | PENDING Kaggle run |
| Best checkpoint loaded (full run) | result JSON `checks.best_checkpoint_loaded` | PENDING Kaggle run |
| `fail_on_any_error` true | config + result JSON | GREEN (static) |

## Static validation defense

`validate_notebook_source(path, profile=...)` parses every code cell with
`ast.parse`, so a broken quote fails locally rather than after a long Kaggle
queue. For both profiles it:

- rejects every CLI flag not on the pinned allowlist: `-m` (Python docs),
  `--disable-pip-version-check`, `--no-cache-dir` (pip General Options), and
  `--upgrade` (pip install Options). `--use-deprecated` and all unknown flags
  fail closed.
- verifies explicit `CELL_KIND` ordering: config, environment, runtime,
  data_copy, template, model, train, result — data copying must precede training.
- verifies referenced workspace paths exist (`configs/...`, `data/...`,
  `scripts/...`) including config-pinned dataset/template paths.
- verifies config parity with `kaggle_full.json`, the smoke truncation pins, the
  byte-pinned template hash, and actual consumption of all 31 keys. The
  preflight profile permits only `name`, `max_steps`, and `warmup_steps` to
  differ; the full profile pins 2073 steps, warmup 50, 50-step eval/save, and
  `load_best_model_at_end`.
- verifies the local `INPUT_ROOT` layout via `check_input_layout.check_layout`.
- writes the canonical report only for a profile's default notebook or when
  `--report` is given; validating a throwaway `--path` copy cannot clobber it.
- is regression-tested: parametrized tests inject a broken quote and a
  deprecated CLI flag into copied notebooks and assert both are rejected.

Both notebooks are also checked byte-for-byte against their builders:
`python scripts/build_preflight_notebook.py --check` and
`python scripts/build_full_notebook.py --check`. Tests additionally assert the
report's `notebook_sha256` equals the on-disk file digest for each profile.

Negative checks (local, 2026-11-28):

```
broken_quote ok= False | cell 2 fails ast.parse: '(' was never closed (line 6, col 17)
deprecated_flag ok= False | deprecated CLI flag in notebook source: --use-deprecated
restored ok= True errors= 0
```

Those two defects are covered by
`test_preflight_static_validation_rejects_queue_loss_defects`, template drift by
`test_preflight_validator_checks_template_digest`, and copy/report isolation by
the builder/hash tests in `tests/test_dataset.py`.

## Local gates (Step 4, run in order from workspace root)

### Gate 1 — full pytest suite: GREEN

Command:

```
.superpowers/venv/Scripts/python.exe -m pytest tests/test_dataset.py -q
```

Output (exit 0, final fix wave):

```
80 passed in 249.06s (0:04:09)
```

### Gate 2 — dataset validator: GREEN

Command:

```
.superpowers/venv/Scripts/python.exe scripts/validate.py
```

Output (exit 0):

```
9/9 checks passed
```

### Gate 3 — full-config self-check: GREEN

Command:

```
.superpowers/venv/Scripts/python.exe scripts/kaggle_run.py --check-only
```

Output (exit 0):

```
SELF-CHECK OK: C:\Users\Azelf\Documents\lorallm\configs\kaggle_full.json (max_steps=2073, dataset=data/final/train.jsonl)
```

### Static gates 4a–4d (new in the final fix wave): GREEN

Run in this order:

```
.superpowers/venv/Scripts/python.exe scripts/build_preflight_notebook.py --check
.superpowers/venv/Scripts/python.exe scripts/build_full_notebook.py --check
.superpowers/venv/Scripts/python.exe scripts/validate_notebook.py
.superpowers/venv/Scripts/python.exe scripts/validate_notebook.py --profile full
.superpowers/venv/Scripts/python.exe scripts/check_input_layout.py --profile preflight
.superpowers/venv/Scripts/python.exe scripts/check_input_layout.py --profile full
```

All six exit 0; the builders report `NOTEBOOK IN SYNC`, the validators report
`STATIC VALIDATION OK`, and the layout checks report `INPUT LAYOUT OK`.

### Gate 4 — 200-step local smoke test: **GREEN**

A local isolated training venv (`.superpowers/train-venv`, Python 3.12 managed by
`uv`) contains CUDA PyTorch 2.11.0+cu128, Unsloth, Transformers v5 and TRL 1.15.
A CPU-only torch build and a TRL API mismatch (`tokenizer` → `processing_class`,
trainer args moved to `SFTConfig`, plain lists → `datasets.Dataset`) were found
and fixed locally before the run. The 3050 lacks a Windows `causal-conv1d` wheel,
so the pinned local smoke uses **BF16 with 1024-token sequences**; the Kaggle
configs stay at 2048 tokens. BF16 is supported on this GPU
(`torch.cuda.is_bf16_supported() == True`).

Command:

```
.superpowers/train-venv/Scripts/python.exe scripts/run_smoke_local.py
```

Result: 200/200 steps in ~17 minutes, no OOM, adapter saved. All checks green:

```
SMOKE PASS: data/smoke_local_result.json (steps=200, checks={'no_oom': True,
'template_parses': True, 'eos_present': True, 'loss_finite': True,
'loss_decreasing': True, 'adapter_saved': True})
```

Loss fell from 1.489 to ~1.08 with finite values throughout. Gate 4 is green;
the remaining blocker is only the Kaggle dry run itself.

## Submission gate (manual, non-negotiable)

1. Never submit without all Step 4 local gates green, both builders' `--check`
   green, and both static reports showing `ok: true` for the exact notebook
   SHA-256 recorded in them.
2. `notebooks/kaggle_full.ipynb` is the **only submittable full-run artifact**.
   `configs/kaggle_full.json` is a spec, not a notebook. Submit the 20-step
   preflight notebook first; only when every checklist item is green may the
   validated full-run notebook be submitted.
3. Submission stays forbidden until `notebooks/kaggle_full.ipynb` exists, is
   byte-identical to its builder, validates green under `--profile full`, and
   gate 4 is green.
4. After submission, make **no edits** to a queued notebook and do **not cancel**
   it. Any defect is handled in a later run or upgrade, never by patching or killing
   the live queue.
5. The Kaggle API is used only for status checks until the user says go.

## V2 run plan (2026-12-04, not submitted)

The v2 dataset is built and validated on branch `dataset-v2`: 11,500 train /
140 eval, 12/12 gates, 101 tests. The v2 Kaggle config and notebook are
regenerated in Task 9 with `max_steps = 2157` (ceil(11500/16)=719 x 3). All
prior failure fixes are pinned: recursive input discovery at
`/kaggle/input/datasets/uxie2000/<slug>/...`, keyword text to the Qwen3.5
processor, underlying-tokenizer token counts, and `configs/kaggle_preflight.json`
in the staged dataset. No v2 submission until the user approves the data review.

### V2 submission (2026-12-04)

Approved by the user. Kaggle account cleaned first (3 kernels, 3 datasets
deleted). Dataset `uxie2000/lorallm-v2` created with the nested layout; kernel
`uxie2000/lorallm-v2-full-training-run` pushed and status **QUEUED**. Details and
resume steps: `docs/v2_run_status.md`.

### V2 version 1 ERROR and fix (2026-12-05)

Version 1 ERRORed in cell 1 with `FULL RUN FAIL: wrong dataset`. The v2 notebook
was forked from v1 and retained five stale pins (dataset/eval paths and eval row
count 100 vs 140). Static validation covers the config, not the notebook's own
`require()` pins. Fixed all pins, made the template cell accept v2's
pre-rendered `text` rows, and added a test that executes the notebook's
config/data-copy/template cells against the real data. Notebook sha256
`58d25020a12e`, 105 tests pass. Version 2 stays unsubmitted until the user
approves the re-push.
