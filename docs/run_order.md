# Run order — Qwen3.5-2B companion LoRA

Single stacked phase of 16-bit LoRA on the frozen abliterated 2B base. Never
QLoRA, never a second training phase, never train on `data/final/eval.jsonl`.
`configs/kaggle_full.json` is the canonical spec; the Kaggle notebook translates
its keys into trainer arguments. Regenerate it any time with
`python scripts/kaggle_run.py`, and verify it with
`python scripts/kaggle_run.py --check-only` (exits non-zero on any drift).

## Step-count computation (why `max_steps` is 2073)

- Train rows: **11,050** (`data/final/train.jsonl`; 100 eval rows held out).
- Effective batch: `per_device_train_batch_size (2) * gradient_accumulation_steps (8) * num_gpus (1)` = **16**.
- Steps per epoch: `ceil(11050 / 16) = ceil(690.625)` = **691**.
- Full run: `691 * epochs (3)` = **2,073 steps**. The smoke run is a separate
  200-step local check and does not continue into the full run.

## 1. Local smoke test (RTX 3050)

Run `python scripts/smoke_test_config.py` to (re)write `configs/smoke_local.json`,
then run 200 steps locally with that config. Requirement: loss is finite and
decreasing, no OOM, the Qwen3.5 template parses, EOS is present, and an adapter
is saved. Do not proceed on a failed smoke test.

Truncation policy is pinned and inherited unchanged by the full run:
`truncation=true`, `truncation_side="left"` (keep the assistant answer at the
end), `max_seq_length_hard_ceiling_multiplier=4` with `max_seq_length=2048`
(hard ceiling 8192 tokens). Validation reports **968** rows above the 2048-token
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

Before submitting, run the Task 8 preflight notebook if it is available — a
20-step dry run on Kaggle's own GPU is mandatory insurance against losing a
full queue slot. Only then submit `configs/kaggle_full.json`: 2073 steps, LR
2e-5, rank-16 LoRA, checkpoint + evaluate every 50 steps, best checkpoint kept
(`save_total_limit=5`, `load_best_model_at_end=true`). Do not start a second
phase or change the LR.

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
If either regresses, return to step 3 with the next-best checkpoint.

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
