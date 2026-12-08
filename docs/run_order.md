> **HISTORICAL (v1).** Superseded by `AI_Companion_Project_Brief.md`. The "never QLoRA / never two phases" lines below describe the v1 plan only and are not operator rules.

# Run order — Qwen3.5-2B companion LoRA

> **2026-12-04:** a v2 dataset rebuild is in progress on branch `dataset-v2`
> (Tasks 1–2 complete). New plan: `docs/superpowers/plans/2026-12-04-dataset-upgrade.md`;
> current state: `docs/dataset_v2_progress.md`. The v1 2,073-step run is COMPLETE.
> No further Kaggle submission without explicit approval.

Single stacked phase of 16-bit LoRA on the frozen abliterated 2B base. Never
QLoRA, never a second training phase, never train on `data/final/eval.jsonl`.
`configs/kaggle_full.json` is the canonical spec; the Kaggle notebook translates
its keys into trainer arguments. Regenerate it any time with
`python scripts/kaggle_run.py`, and verify it with
`python scripts/kaggle_run.py --check-only` (exits non-zero on any drift).

**`notebooks/kaggle_full.ipynb` is the only submittable full-run artifact.**
Kaggle queues notebooks, not JSON configs. It is generated deterministically by
`python scripts/build_full_notebook.py` (verify with `--check`) and statically
validated by `python scripts/validate_notebook.py --profile full`.
**Submission stays forbidden until that notebook exists, is byte-identical to
its builder, and validates green.** The 20-step preflight failed; the **full 2,073-step
run was submitted 2026-11-30** as `uxie2000/lorallm-2073-step-full-training-run`
(status QUEUED) with the upgraded dataset. Do not submit anything further without
explicit approval.

Observed 2026-12-02: Kaggle mounts private datasets at
`/kaggle/input/datasets/uxie2000/lorallm-full` (and the equivalent
`/kaggle/input/datasets/uxie2000/lorallm-preflight`), not at
`/kaggle/input/<slug>`. The notebooks now search recursively.

## Step-count computation (why `max_steps` is 2073)

- Train rows: **11,050** (`data/final/train.jsonl`; 100 eval rows held out).
- Effective batch: `per_device_train_batch_size (2) * gradient_accumulation_steps (8) * num_gpus (1)` = **16**.
- Steps per epoch: `ceil(11050 / 16) = ceil(690.625)` = **691**.
- Full run: `691 * epochs (3)` = **2,073 steps**. The smoke run is a separate
  200-step local check and does not continue into the full run.

## 1. Local smoke test (RTX 3050)

Run `python scripts/smoke_test_config.py` to (re)write `configs/smoke_local.json`,
then execute `python scripts/run_smoke_local.py` from the local training venv
(`.superpowers/train-venv`) to run 200 steps locally from that config. Requirement:
loss is finite and decreasing, no OOM, the Qwen3.5 template parses, EOS is present,
and an adapter is saved. The runner fails closed (exit 2, no result file) when
`torch` or `unsloth` is absent, printing `SMOKE BLOCKED` / `GATE 4 REMAINS CLOSED`.

**Gate 4 is GREEN on the RTX 3050**: 200/200 steps, no OOM, all checks passed.
The 3050 has no Windows `causal-conv1d` wheel, so the local smoke uses **BF16
with 1024-token sequences**; Kaggle configs stay at 2048 tokens. Do not proceed
on a failed or blocked smoke test.

Truncation policy is pinned and inherited unchanged by the full run:
`truncation=true`, `truncation_side="left"` (keep the assistant answer at the
end), `max_seq_length_hard_ceiling_multiplier=4` with Kaggle `max_seq_length=2048`
(hard ceiling 8192 tokens; the local smoke uses 1024/4096). Validation reports **968** rows above the 2048-token
cap by the chars/4 estimate; all of them are left-truncated, **none are dropped**
(`drop_overlength_rows=false`). A row above the hard ceiling is a hard failure
(`fail_on_hard_ceiling=true`, with `fail_on_any_error=true` for every other fault),
not a silent clip. Tool-call records keep the pinned raw JSON envelope in
assistant content verbatim (`preserve_tool_call_envelope=true`); nothing
re-serializes those messages.

The dataset renderer pin is carried into the run spec unchanged:
`chat_template_file="scripts/qwen35_chat_template.jinja"` and
`eos_token="<|im_end|>"` (both read from `scripts/assemble.py` when the config is
generated, never re-typed). The notebook must apply that exact template and EOS
to every record.

## 2. Kaggle full run

Before submitting, run the Task 8 preflight notebook
(`notebooks/kaggle_preflight.ipynb`) — a 20-step dry run on Kaggle's own GPU is
mandatory insurance against losing a full queue slot. Only then submit the
validated `notebooks/kaggle_full.ipynb` (never the JSON config alone): 2073
steps, LR 2e-5, rank-16 LoRA, checkpoint + evaluate every 50 steps, best
checkpoint kept (`save_total_limit=5`, `load_best_model_at_end=true`). Do not
start a second phase or change the LR.

### Kaggle input dataset slugs and layout

The notebooks read inputs relative to these exact Kaggle input dataset roots
(overridable with `LORALLM_KAGGLE_INPUT`):

- Preflight: `/kaggle/input/lorallm-preflight` — `configs/kaggle_preflight.json`,
  `configs/kaggle_full.json`, `scripts/qwen35_chat_template.jinja`,
  `data/final/train.jsonl`, `data/final/eval.jsonl` (attached but never trained on).
- Full run: `/kaggle/input/lorallm-full` — `configs/kaggle_full.json`,
  `scripts/qwen35_chat_template.jinja`, `data/final/train.jsonl` (all 11050 rows),
  `data/final/eval.jsonl` (all 100 held-out rows, evaluated only).

Check the local mirror before queueing with
`python scripts/check_input_layout.py --profile preflight` and
`python scripts/check_input_layout.py --profile full`; the same check is embedded
in the static validator's `input_layout` report field.

### Step 4 local gates (all green, including gate 4)

```
python scripts/build_preflight_notebook.py --check
python scripts/build_full_notebook.py --check
python scripts/validate_notebook.py
python scripts/validate_notebook.py --profile full
python scripts/check_input_layout.py --profile preflight
python scripts/check_input_layout.py --profile full
python scripts/run_smoke_local.py        # GREEN locally: BF16, 1024 tokens, 200 steps
```

See `docs/kaggle_preflight.md` for exact commands, outputs, and the explicit
submission gate. Gate 4 is green; the 20-step Kaggle preflight must still pass
before the full run is submitted.

## 3. Evaluate checkpoints

Rank all saved checkpoints on the held-out 100-case set by `eval_loss`
(lower is better). Confirm identity facts without a system prompt, no lore
leakage, correct tool-call envelopes, and that the eval set was never trained
on. Promote only the best-ranked checkpoint.

## 4. Merge FP16 master

Merge the winning LoRA adapter into the FP16 base and save a standalone
FP16 model. The base stays frozen throughout; do not quantize the base before
merging.

## 5. Quantize Q4

Convert the FP16 master to a Q4 (e.g. Q4_K_M) artifact for deployment.

## 6. Benchmark

Measure quality on the held-out eval set and latency/memory on the target host.
Test **everything** the user asked for: web research (Reddit/YouTube freshness and
source quality), file generation, general assistant capability, tool calling,
persona/voice, "new thing doesn't exist" false denial (e.g. Qwen3.8-style questions
answered from older data), and compaction continuity at 8K/16K/32K. Compare base,
adapter, FP16 master and Q4. No distillation before this. If either quality or
latency regresses, return to step 3 with the next-best checkpoint.

## 7. Deploy

Ship the benchmarked Q4 artifact with the Kokomi/Azelf companion identity and
non-thinking default; keep the FP16 master as the rollback source.

## Required translation keys (Kaggle notebook contract)

`configs/kaggle_full.json` is a canonical spec, not a ready-made Trainer call.
The following custom/non-Trainer keys must be translated explicitly by the
Kaggle notebook; native Trainer arguments (learning rate, `max_steps`, batch
sizes, save/eval cadence, seed) are deliberately not in this list.
`python scripts/kaggle_run.py --check-only` fails if the list is missing,
incomplete, undocumented here, or if any listed key is absent from the config.
Task 8's notebook validator enforces actual consumption of every key.

```
name
dataset
eval_dataset
model
trainer
stacked_phase
training_phases
epochs
num_gpus
effective_batch_size
lora_rank
lora_alpha
lora_dropout
max_seq_length
truncation
truncation_side
max_seq_length_hard_ceiling_multiplier
drop_overlength_rows
fail_on_hard_ceiling
dtype
load_in_4bit
load_in_8bit
enable_thinking
fail_on_any_error
ranked_checkpoint_evaluation
checkpoint_selection_metric
checkpoint_selection_mode
preserve_tool_call_envelope
chat_template_file
eos_token
required_translation_keys
```

Ranking keys must stay consistent: `checkpoint_selection_mode=min` with
`metric_for_best_model=checkpoint_selection_metric=eval_loss`,
`greater_is_better=false`, `load_best_model_at_end=true`, and a positive
`save_total_limit` keep the best five checkpoints by held-out `eval_loss`.
