# Kaggle preflight gate (Task 8)

Mandatory gate before any `configs/kaggle_full.json` submission. **No submission
was made while creating these artifacts.** The Kaggle API is used only for status
checks, and any submission requires the user's explicit go-ahead.

**Overall status: NOT CLEARED FOR SUBMISSION.** Static validation and local
gates 1–3 are green, but the 200-step local smoke test (gate 4) was not run, and
the Kaggle dry-run checklist items are inherently pending until a Kaggle run.


## Artifacts

- `configs/kaggle_preflight.json` — 20-step config derived byte-for-byte from
  the pinned `configs/kaggle_full.json`, changing only `name` and `max_steps`.
  Its 31 `required_translation_keys`, template, EOS, truncation pins, 16-bit
  LoRA settings, and full-run recipe (batch 2, grad accum 8, 1 GPU, 3 epochs,
  2073 steps) are unchanged.
- `notebooks/kaggle_preflight.ipynb` — the exact source intended for submission.
  Generated deterministically by `scripts/build_preflight_notebook.py`;
  `--check` fails on drift.
- `scripts/validate_notebook.py` — local static validator; writes the pass/fail
  report to `docs/kaggle_preflight_static_report.json`.
- `docs/kaggle_preflight.md` — this gate/checklist.

Notebook SHA-256: `8e40a5bb78fe59babf33f5445bfce2f38fe3788f87a82f90abc0751af1fffabd`
(from the most recent static validation report; re-run the validator after any
edit and record the new hash). Full config keeps `warmup_steps=50`; the preflight
uses the explicit parity exception `warmup_steps=2` so warmup fits inside the
20-step dry run. The validator also checks the pinned Qwen3.5 template SHA-256
locally (`273d8e0e683b885071fb17e08d71e5f2a5ddfb5309756181681de4f5a1822d80`).

## What the notebook does

1. Reads `configs/kaggle_preflight.json` from the attached Kaggle dataset,
   translates every custom key, and fails fast on any pinned-value drift.
2. Installs Transformers v5 + Unsloth using only allowlisted pip/python flags.
3. Prints `torch.cuda.get_device_name(0)` and
   `torch.cuda.is_bf16_supported()`; checks `transformers.__version__` major 5.
4. Copies the config, byte-pinned template, and first 20 train records **before**
   training. The held-out `data/final/eval.jsonl` is never copied or trained on.
5. Renders the 20 records with the full pinned Qwen3.5 Jinja template, compares
   against the dataset's pre-rendered `text`, and checks EOS `<|im_end|>`.
6. Loads `huihui-ai/Huihui-Qwen3.5-2B-abliterated` in FP16 (never QLoRA) and
   attaches a rank-16 LoRA adapter.
7. Runs 20 steps with batch 2 / grad-accum 8, checks loss finite and decreasing,
   saves a tiny adapter, and writes `kaggle_preflight_result.json`.

## Operator checklist (all must be green on Kaggle before the full run)

| Check | Where recorded | Status |
| --- | --- | --- |
| GPU detected | notebook stdout + result JSON `gpu_name` | PENDING Kaggle run |
| BF16 flag recorded | notebook stdout + result JSON `bf16_supported` | PENDING Kaggle run |
| No OOM | result JSON `checks.no_oom` | PENDING Kaggle run |
| Template parses and matches 20 records | result JSON `checks.template_parses` | PENDING Kaggle run |
| EOS present on every record | result JSON `checks.eos_present` | PENDING Kaggle run |
| Loss finite and decreasing | result JSON `checks.loss_finite`, `checks.loss_decreasing` | PENDING Kaggle run |
| Adapter saved | result JSON `checks.adapter_saved` | PENDING Kaggle run |
| `fail_on_any_error` true | config + result JSON | GREEN (static) |

## Static validation defense

`validate_notebook_source(path)` parses every code cell with `ast.parse`, so a
broken quote fails locally rather than after a long Kaggle queue. It also:

- rejects every CLI flag not on the pinned allowlist: `-m` (Python docs),
  `--disable-pip-version-check`, `--no-cache-dir` (pip General Options), and
  `--upgrade` (pip install Options). `--use-deprecated` and all unknown flags
  fail closed.
- verifies explicit `CELL_KIND` ordering: config, environment, runtime,
  data_copy, template, model, train, result — data copying must precede training.
- verifies referenced workspace paths exist (`configs/...`, `data/...`,
  `scripts/...`) including config-pinned dataset/template paths.
- verifies config parity with `kaggle_full.json` (only `name`, `max_steps`, and
  `warmup_steps` differ; warmup is pinned to 2), the smoke truncation pins, the
  byte-pinned template hash, and actual consumption of all 31 keys.
- writes the canonical report only for the default notebook or when `--report`
  is given; validating a throwaway `--path` copy cannot clobber it.
- is regression-tested: parametrized tests inject a broken quote and a
  deprecated CLI flag into copied notebooks and assert both are rejected.

Negative checks (local, 2026-11-28):

```
broken_quote ok= False | cell 2 fails ast.parse: '(' was never closed (line 6, col 17)
deprecated_flag ok= False | deprecated CLI flag in notebook source: --use-deprecated
restored ok= True errors= 0
```

Those two defects are now covered by parametrized tests in `tests/test_dataset.py`
(`test_preflight_static_validation_rejects_queue_loss_defects`), and template
drift by `test_preflight_validator_checks_template_digest`. The real notebook was
re-validated afterwards, leaving the committed report at `ok: true`.

## Local gates (Step 4, run in order from workspace root)

### Gate 1 — full pytest suite: GREEN

Command:

```
.superpowers/venv/Scripts/python.exe -m pytest tests/test_dataset.py -q
```

Output (exit 0):

```
......................................................................   [100%]
70 passed in 256.86s (0:04:16)
```

### Gate 2 — dataset validator: GREEN

Command:

```
.superpowers/venv/Scripts/python.exe scripts/validate.py
```

Output (exit 0):

```
CHECK                              RESULT DETAIL
identity_without_system_prompt     PASS   distinct identity phrasings name/spouse/gender/role=[47, 60, 23, 35] (min 20); system-prompt identity rows=0
no_lore_leakage                    PASS   persona lore hits=0
template_eos_non_thinking          PASS   rows failing template/EOS/non-thinking=0 of 11150
sequence_length_ceiling            PASS   max_seq_length=2048, hard_ceiling_tokens=8192, over_length_rows=968, above_hard_ceiling=0 (chars/4 estimate)
tool_call_envelope                 PASS   assistant_envelopes=540, malformed=0, rows_without_envelope=60 (clarification/refusal replies are valid), native tool_calls keys=0
general_majority                   PASS   general 8964/11050 = 0.8112 (floor 0.60)
task_diversity                     PASS   task categories={'code': 1182, 'creative_writing': 1110, 'information_seeking': 737, 'instruction_following': 4398, 'math': 807, 'reasoning': 766}, below 100={}
license_allowlist                  PASS   general rows=9000, disallowed/unlicensed=0 sample=[]
eval_holdout                       PASS   eval rows=100 (want 100), quotas_ok=True, train/eval overlap=0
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

### Gate 4 — 200-step local smoke test from `configs/smoke_local.json`: **NOT RUN**

An RTX 3050 (6144 MiB) is present, as reported by `nvidia-smi`, but the local
environment cannot execute the smoke test:

- Neither the gitignored validation venv nor the system interpreter has
  `torch` or `unsloth` installed (`importlib.util.find_spec('torch')` and
  `find_spec('unsloth')` both return `None`).
- `scripts/` contains no training runner — `scripts/smoke_test_config.py` only
  (re)writes the config; it does not train or save an adapter.
- Installing a CUDA PyTorch/Unsloth stack and downloading the 2B base was not
  attempted as part of this static-preflight task.

No smoke result is fabricated. **Because this gate is not green, no Kaggle
submission is permitted yet.** The operator must run the 200-step smoke test on
a prepared local environment (loss finite/decreasing, no OOM, template parses,
EOS present, adapter saved) before submitting anything.

## Submission gate (manual, non-negotiable)

1. Never submit without all Step 4 local gates green **and**
   `docs/kaggle_preflight_static_report.json` showing `ok: true` for the exact
   notebook SHA-256 above.
2. Submit the 20-step preflight notebook first. Only when every checklist item
   is green may `configs/kaggle_full.json` be submitted.
3. After submission, make **no edits** to a queued notebook. If a defect is
   found, cancel the queued run, fix, statically re-validate, and resubmit from
   scratch — never patch a live queue.
4. The Kaggle API is used only for status checks until the user says go.
