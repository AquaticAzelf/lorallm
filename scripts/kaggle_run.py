"""Build and self-check the Kaggle full-run config for the 2B companion LoRA.

The full run is a direct, scaled-up continuation of ``configs/smoke_local.json``:
one stacked phase of 16-bit LoRA on the frozen abliterated 2B base, never QLoRA.
This module is deliberately fail-fast because Kaggle queue time is expensive: it
refuses to emit a config if the pinned truncation policy has drifted, if the
training rows changed, or if the derived step count does not match the recipe.

Step-count arithmetic (single Kaggle GPU)::

    effective_batch = per_device_batch * grad_accum * num_gpus = 2 * 8 * 1 = 16
    steps_per_epoch = ceil(11050 train rows / 16) = 691
    max_steps       = 691 * 3 epochs = 2073

Truncation policy from Task 6 fix round 1 is consumed verbatim from the smoke
config: ``truncation=True``, ``truncation_side="left"`` (keep the assistant
answer), ``max_seq_length_hard_ceiling_multiplier=4`` (hard ceiling 8192
tokens). Rows between 2048 and 8192 tokens are left-truncated; the 968 rows
flagged by the validator are truncated, never dropped. A row above the hard
ceiling is a hard failure because ``fail_on_hard_ceiling`` is pinned true.
Tool-call records keep their pinned raw JSON envelope in assistant content;
the runner never re-serializes those messages.

``self_check()`` compares config values against the pinned recipe constants,
not against values derived from the config itself, so self-consistent drift
(epochs 2 with a recomputed max_steps) still fails. Custom/non-Trainer keys are
enumerated in ``required_translation_keys`` and must be documented in the
runbook; Task 8's notebook validator enforces their actual consumption.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SMOKE_CONFIG_PATH = ROOT / "configs" / "smoke_local.json"
FULL_CONFIG_PATH = ROOT / "configs" / "kaggle_full.json"

TRAIN_REL = "data/final/train.jsonl"
EVAL_REL = "data/final/eval.jsonl"
RUNBOOK_REL = "docs/run_order.md"
EXPECTED_TRAIN_ROWS = 11050
EXPECTED_EVAL_ROWS = 100

# These are Task 6 fix round 1 pins. They are read from the smoke config, not
# re-typed, so the two runs cannot silently diverge on truncation policy.
PINNED_KEYS = ("truncation", "truncation_side", "max_seq_length_hard_ceiling_multiplier")
PINNED_VALUES = {
    "truncation": True,
    "truncation_side": "left",
    "max_seq_length_hard_ceiling_multiplier": 4,
}

# Full-run recipe: larger micro-batch than the 6 GB RTX 3050 smoke test, but
# still one stacked phase with the same LR and frequent checkpointing.
PER_DEVICE_BATCH = 2
GRAD_ACCUM = 8
NUM_GPUS = 1
EPOCHS = 3
SAVE_STEPS = 50
MAX_SEQ_LENGTH = 2048

# Custom/non-Trainer keys that the Kaggle notebook must translate explicitly.
# Native HF Trainer arguments (learning_rate, max_steps, batch sizes, save/eval
# cadence, seed, ...) are intentionally absent. Task 8's validator checks that
# the notebook consumes every key listed here.
REQUIRED_TRANSLATION_KEYS = (
    "name", "dataset", "eval_dataset", "model", "trainer",
    "stacked_phase", "training_phases", "epochs", "num_gpus",
    "effective_batch_size", "lora_rank", "lora_alpha", "lora_dropout",
    "max_seq_length", "truncation", "truncation_side",
    "max_seq_length_hard_ceiling_multiplier", "drop_overlength_rows",
    "fail_on_hard_ceiling", "dtype", "load_in_4bit", "load_in_8bit",
    "enable_thinking", "fail_on_any_error", "ranked_checkpoint_evaluation",
    "checkpoint_selection_metric", "checkpoint_selection_mode",
    "preserve_tool_call_envelope", "chat_template_file", "eos_token",
    "required_translation_keys",
)


def pinned_template_contract() -> tuple[str, str]:
    """Return the chat-template path and EOS pinned by ``scripts/assemble.py``.

    Importing the assembler (rather than re-typing literals) keeps the run
    config tied to the exact template and EOS the dataset was rendered with.
    """
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from scripts.assemble import EOS, TEMPLATE_PATH  # noqa: E402

    return TEMPLATE_PATH.relative_to(ROOT).as_posix(), EOS


def load_smoke_config(root: Path | str | None = None) -> dict:
    """Load the pinned local smoke config that the full run inherits from."""
    base = Path(root) if root is not None else ROOT
    return json.loads((base / "configs" / "smoke_local.json").read_text(encoding="utf-8"))


def count_rows(path: Path) -> int:
    """Count non-blank JSONL lines without parsing payloads."""
    with path.open(encoding="utf-8") as handle:
        return sum(1 for line in handle if line.strip())


def effective_batch_size(per_device_batch: int, grad_accum: int,
                         num_gpus: int = 1) -> int:
    """Global batch size used for the step-count computation."""
    if min(per_device_batch, grad_accum, num_gpus) <= 0:
        raise ValueError("batch sizes and GPU count must be positive")
    return per_device_batch * grad_accum * num_gpus


def compute_max_steps(rows: int, per_device_batch: int, grad_accum: int,
                      epochs: int, num_gpus: int = 1) -> int:
    """ceil(rows / effective_batch) * epochs, with strict positive inputs."""
    if min(rows, epochs) <= 0:
        raise ValueError("row count and epoch count must be positive")
    steps_per_epoch = math.ceil(
        rows / effective_batch_size(per_device_batch, grad_accum, num_gpus)
    )
    return steps_per_epoch * epochs


def self_check(cfg: dict, root: Path | str | None = None) -> bool:
    """Fail fast on any config drift that would waste a Kaggle queue slot."""
    base = Path(root) if root is not None else ROOT
    required = {
        "stacked_phase", "training_phases", "learning_rate", "save_steps",
        "dataset", "eval_dataset", "dtype", "load_in_4bit", "load_in_8bit",
        "enable_thinking", "fail_on_any_error", "fail_on_hard_ceiling",
        "truncation", "truncation_side",
        "max_seq_length_hard_ceiling_multiplier", "max_seq_length",
        "drop_overlength_rows", "preserve_tool_call_envelope",
        "ranked_checkpoint_evaluation", "checkpoint_selection_metric",
        "checkpoint_selection_mode", "metric_for_best_model",
        "greater_is_better", "load_best_model_at_end", "save_total_limit",
        "eval_strategy", "eval_steps", "max_steps", "epochs",
        "per_device_train_batch_size", "gradient_accumulation_steps", "num_gpus",
        "chat_template_file", "eos_token", "required_translation_keys",
    }
    missing = sorted(required - set(cfg))
    if missing:
        raise ValueError(f"config missing required keys: {missing}")

    if cfg["stacked_phase"] is not True or cfg["training_phases"] != 1:
        raise ValueError("one stacked training phase is required")
    if cfg["learning_rate"] != 2e-5:
        raise ValueError("learning_rate must be 2e-5")
    if cfg["save_steps"] <= 0:
        raise ValueError("save_steps must be positive: frequent checkpoints are required")
    if cfg["dataset"] != TRAIN_REL:
        raise ValueError(f"dataset must be {TRAIN_REL}")
    if cfg["eval_dataset"] != EVAL_REL or cfg["eval_dataset"] == cfg["dataset"]:
        raise ValueError("held-out eval set must stay separate from train holdout")

    # Recipe constants are authoritative: self-consistent drift (e.g. 2 epochs
    # with a recomputed max_steps) must still fail.
    for key, value in (
        ("per_device_train_batch_size", PER_DEVICE_BATCH),
        ("gradient_accumulation_steps", GRAD_ACCUM),
        ("num_gpus", NUM_GPUS),
        ("epochs", EPOCHS),
    ):
        if cfg[key] != value:
            raise ValueError(f"pinned recipe drift: {key}={cfg[key]!r} != {value!r}")
    if cfg.get("effective_batch_size") != effective_batch_size(
        PER_DEVICE_BATCH, GRAD_ACCUM, NUM_GPUS
    ):
        raise ValueError("effective_batch_size must be 16 for the pinned recipe")

    for key, value in PINNED_VALUES.items():
        if cfg[key] != value:
            raise ValueError(
                f"pinned truncation policy drift: {key}={cfg[key]!r} != {value!r}"
            )
    if cfg["max_seq_length"] != MAX_SEQ_LENGTH or (
        cfg["max_seq_length"] * cfg["max_seq_length_hard_ceiling_multiplier"]
        != MAX_SEQ_LENGTH * 4
    ):
        raise ValueError(f"hard ceiling must be {MAX_SEQ_LENGTH * 4} tokens")
    if cfg["drop_overlength_rows"] is not False:
        raise ValueError("over-length rows must be truncated, never dropped")
    if cfg["fail_on_hard_ceiling"] is not True:
        raise ValueError("fail_on_hard_ceiling must be true")

    if cfg["dtype"] != "bfloat16" or (cfg["load_in_4bit"] is not False
                                     or cfg["load_in_8bit"] is not False):
        raise ValueError("QLoRA is forbidden: use 16-bit LoRA on a frozen base")
    if cfg["enable_thinking"] is not False:
        raise ValueError("non-thinking default is required")
    if cfg["fail_on_any_error"] is not True:
        raise ValueError("fail_on_any_error must be true for a fail-fast run")
    if cfg["preserve_tool_call_envelope"] is not True:
        raise ValueError(
            "preserve_tool_call_envelope must be true: raw tool JSON must not be re-serialized"
        )

    # Checkpoint-ranking keys must agree with one another.
    if cfg["ranked_checkpoint_evaluation"] is not True:
        raise ValueError("ranked checkpoint evaluation is required")
    if cfg["checkpoint_selection_metric"] != "eval_loss":
        raise ValueError("checkpoints must be ranked on held-out eval_loss")
    if cfg["checkpoint_selection_mode"] != "min":
        raise ValueError("checkpoint_selection_mode must be 'min' for eval_loss")
    if cfg["metric_for_best_model"] != cfg["checkpoint_selection_metric"]:
        raise ValueError("metric_for_best_model must match checkpoint_selection_metric")
    if cfg["greater_is_better"] is not False:
        raise ValueError("greater_is_better must be false when ranking by min eval_loss")
    if cfg["load_best_model_at_end"] is not True:
        raise ValueError("load_best_model_at_end must be true for ranked checkpoint evaluation")
    if not isinstance(cfg["save_total_limit"], int) or cfg["save_total_limit"] <= 0:
        raise ValueError("save_total_limit must be a positive integer")
    if cfg["eval_strategy"] != "steps" or cfg["eval_steps"] != cfg["save_steps"]:
        raise ValueError("eval_steps must equal save_steps for ranked checkpoint evaluation")

    # Template/EOS must match the pinned dataset renderer, not re-typed literals.
    template_rel, eos = pinned_template_contract()
    if cfg["chat_template_file"] != template_rel:
        raise ValueError(f"chat_template_file must be {template_rel!r}")
    if cfg["eos_token"] != eos:
        raise ValueError(f"eos_token must be {eos!r} from scripts/assemble.py")
    if not (base / cfg["chat_template_file"]).is_file():
        raise ValueError(f"pinned chat template missing: {cfg['chat_template_file']}")

    # Custom keys must be enumerated and documented for notebook translation.
    listed = cfg["required_translation_keys"]
    if (not isinstance(listed, (list, tuple))
            or len(listed) != len(REQUIRED_TRANSLATION_KEYS)
            or set(listed) != set(REQUIRED_TRANSLATION_KEYS)):
        raise ValueError("required_translation_keys must list every custom key exactly once")
    absent = sorted(set(listed) - set(cfg))
    if absent:
        raise ValueError(f"required_translation_keys references absent config keys: {absent}")
    runbook = base / RUNBOOK_REL
    if not runbook.is_file():
        raise ValueError(f"runbook missing: {RUNBOOK_REL}")
    documented = runbook.read_text(encoding="utf-8")
    undocumented = [key for key in REQUIRED_TRANSLATION_KEYS if key not in documented]
    if undocumented:
        raise ValueError(
            f"required_translation_keys undocumented in {RUNBOOK_REL}: {undocumented}"
        )

    expected_steps = compute_max_steps(
        EXPECTED_TRAIN_ROWS, PER_DEVICE_BATCH, GRAD_ACCUM, EPOCHS, NUM_GPUS
    )
    if cfg["max_steps"] != expected_steps:
        raise ValueError(
            f"max_steps={cfg['max_steps']} does not match computed {expected_steps}"
        )
    return True


def build_config(root: Path | str | None = None) -> dict:
    """Derive the full-run config from the pinned smoke config and train rows."""
    base = Path(root) if root is not None else ROOT
    smoke = load_smoke_config(base)

    for key in PINNED_KEYS:
        if smoke.get(key) != PINNED_VALUES[key]:
            raise ValueError(
                f"smoke config pin drift: {key}={smoke.get(key)!r} != {PINNED_VALUES[key]!r}"
            )

    train_rows = count_rows(base / TRAIN_REL)
    if train_rows != EXPECTED_TRAIN_ROWS:
        raise ValueError(f"expected {EXPECTED_TRAIN_ROWS} train rows, found {train_rows}")
    eval_rows = count_rows(base / EVAL_REL)
    if eval_rows != EXPECTED_EVAL_ROWS:
        raise ValueError(f"expected {EXPECTED_EVAL_ROWS} eval rows, found {eval_rows}")

    max_steps = compute_max_steps(
        train_rows, PER_DEVICE_BATCH, GRAD_ACCUM, EPOCHS, NUM_GPUS
    )
    template_rel, eos = pinned_template_contract()
    cfg = {
        "name": "kaggle_full",
        "dataset": TRAIN_REL,
        "eval_dataset": EVAL_REL,
        "model": smoke["model"],
        "stacked_phase": True,
        "training_phases": 1,
        "learning_rate": 2e-5,
        "epochs": EPOCHS,
        "max_steps": max_steps,
        "per_device_train_batch_size": PER_DEVICE_BATCH,
        "gradient_accumulation_steps": GRAD_ACCUM,
        "num_gpus": NUM_GPUS,
        "effective_batch_size": effective_batch_size(PER_DEVICE_BATCH, GRAD_ACCUM, NUM_GPUS),
        "lora_rank": smoke["lora_rank"],
        "lora_alpha": smoke["lora_alpha"],
        "lora_dropout": smoke["lora_dropout"],
        "max_seq_length": MAX_SEQ_LENGTH,
        "truncation": smoke["truncation"],
        "truncation_side": smoke["truncation_side"],
        "max_seq_length_hard_ceiling_multiplier": smoke[
            "max_seq_length_hard_ceiling_multiplier"
        ],
        "drop_overlength_rows": False,
        "fail_on_hard_ceiling": True,
        "gradient_checkpointing": smoke["gradient_checkpointing"],
        "dtype": smoke["dtype"],
        "load_in_4bit": smoke["load_in_4bit"],
        "load_in_8bit": smoke["load_in_8bit"],
        "optim": smoke["optim"],
        "trainer": smoke["trainer"],
        "enable_thinking": smoke["enable_thinking"],
        "save_steps": SAVE_STEPS,
        "save_total_limit": 5,
        "eval_strategy": "steps",
        "eval_steps": SAVE_STEPS,
        "logging_steps": smoke["logging_steps"],
        "warmup_steps": 50,
        "seed": smoke["seed"],
        "fail_on_any_error": smoke["fail_on_any_error"],
        "ranked_checkpoint_evaluation": True,
        "checkpoint_selection_metric": "eval_loss",
        "checkpoint_selection_mode": "min",
        "load_best_model_at_end": True,
        "metric_for_best_model": "eval_loss",
        "greater_is_better": False,
        "preserve_tool_call_envelope": True,
        "chat_template_file": template_rel,
        "eos_token": eos,
        "required_translation_keys": list(REQUIRED_TRANSLATION_KEYS),
    }
    self_check(cfg, base)
    return cfg


def write_config(path: Path | str | None = None,
                 root: Path | str | None = None) -> Path:
    """Write the self-checked full config as deterministic UTF-8 JSON."""
    base = Path(root) if root is not None else ROOT
    target = Path(path) if path is not None else base / "configs" / "kaggle_full.json"
    cfg = build_config(base)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(cfg, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=FULL_CONFIG_PATH,
                        help="where to write the JSON config")
    parser.add_argument("--check-only", action="store_true",
                        help="only self-check the existing config; write nothing")
    args = parser.parse_args()

    if args.check_only:
        cfg = json.loads(args.output.read_text(encoding="utf-8"))
        self_check(cfg)
        print(f"SELF-CHECK OK: {args.output} "
              f"(max_steps={cfg['max_steps']}, dataset={cfg['dataset']})")
    else:
        print(write_config(args.output))


if __name__ == "__main__":
    main()
