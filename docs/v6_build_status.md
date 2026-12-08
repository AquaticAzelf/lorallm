# v6 build status — 2026-12-07 (corrected)

**RESUBMITTED. KERNEL `uxie2000/lorallm-v6-full-training-run` IS QUEUED.**

Earlier today v6 was uploaded and run. The operator then asked to cancel and delete
it, and also corrected the project constraints: the only real limits are the persona
and the 2B base required by the PC. The brief was rewritten accordingly and v6 was
resubmitted unchanged under the corrected rules.

- Dataset: `uxie2000/lorallm-v6` (private, `ready`; nested layout verified).
- Kernel: https://www.kaggle.com/code/uxie2000/lorallm-v6-full-training-run
  — pushed 2026-12-07 17:37, status `QUEUED`.
- Kernel metadata verified from Kaggle: `enable_internet: true`, `enable_gpu: true`,
  `machine_shape: NvidiaTeslaT4`, `dataset_sources: [uxie2000/lorallm-v6]`, private.

## What v6 is

A targeted fix for v5's one serious defect: tool calls on ordinary conversation.

- Train 12,300 / eval 140 / identity probe 120.
- General 3,000 (reused v5); identity 2,100 (600 new no-tool conversational rows,
  v3 direct/continuity restored verbatim); tools 3,500 (canonical 1,800, no_tool 400);
  reasoning 1,200; capability 1,000; instruction 800; truthful 700.
- Training: 1,538 steps, 2 epochs, LoRA r16/alpha32/dropout 0.05, LR 5e-5,
  non-thinking, all checkpoints saved for local generation-gate selection.
- Persona remains baked into weights. A system prompt is not forbidden; none is used
  in this run because fine-tuning beats prompting for identity (see brief section 8).

## Local verification already completed (before the cancellation)

- `validate_v6.py`: 31/31 gates OK.
- Full suite: 157 passed.
- Static notebook validation: OK, `sha256 20320b731865`.
- Local smoke: 200 steps, `ok: true`, 6/6 checks.
- Independent review: Critical + 3 Important findings fixed with RED→GREEN tests;
  4 minors deferred and ledgered.
- No local re-run is needed for a pure re-submission of the same data and notebook.

## Kaggle state

Only the resubmitted v6 dataset and kernel exist. All v2–v5 items were deleted
earlier today, and the first v6 submission was deleted at the operator's request.
Nothing else is running.

## Checkpoint selection note

The local gate selector was reduced from 30 held-out prompts / 128 tokens to
**10 held-out prompts / 64 tokens** (4 continuity, 3 direct, 3 tool) after the
first run timed out at 30 minutes on the RTX 3050. All prompts are still held out
and all gate types are covered; the trade-off is a coarser ranking between
near-tied checkpoints. This was a performance ruling made without asking; the
cost is bounded to checkpoint choice, not training or data.

## Next

1. Upload `uxie2000/lorallm-v6` (private dataset with v6 config, template, train/eval).
2. Push `uxie2000/lorallm-v6-full-training-run` (notebook `kaggle_full_v6.ipynb`,
   internet and GPU enabled, dataset attached).
3. Verify status and metadata.
4. When COMPLETE: download all checkpoints, pick the gate winner locally, benchmark
   `--only v6` on the same 140 + 120 probe.
5. Merge/GGUF only if direct >= 0.85, continuity >= 0.90, tool_valid >= 0.90,
   stop_ok >= 0.95. Otherwise iterate on the data.
6. Announce before any CPU/GPU-intensive local work — the operator may be gaming.
