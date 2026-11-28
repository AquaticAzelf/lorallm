"""Emit the 200-step local smoke-test config for the RTX 3050 (16-bit LoRA)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT / "configs" / "smoke_local.json"


def build_config() -> dict:
    """Return the pinned local smoke-test settings.

    The 2B base stays in FP16 (never 4-bit/QLoRA). Blue-gradient memory on a
    6 GB RTX 3050 is tight: batch 1, gradient checkpointing, an 8-bit AdamW
    optimizer state and Unsloth's memory-efficient trainer are all part of the
    pinned recipe.

    Truncation policy (Task 6 fix round 1): rows estimated above 2048 tokens
    are truncated from the LEFT so the assistant answer at the end survives;
    rows estimated above 4x the cap are a hard failure, not silently clipped.
    The validator reports how many rows exceed the cap; it never drops or
    rewrites dataset rows. Token estimate is chars/4 when no tokenizer is
    available, which is the case in the local validation suite.
    """
    return {
        "name": "smoke_local",
        "dataset": "data/final/train.jsonl",
        "model": "huihui-ai/Huihui-Qwen3.5-2B-abliterated",
        "max_steps": 200,
        "stacked_phase": True,
        "learning_rate": 2e-5,
        "lora_rank": 16,
        "lora_alpha": 32,
        "lora_dropout": 0.0,
        "max_seq_length": 1024,
        "truncation": True,
        "truncation_side": "left",
        "max_seq_length_hard_ceiling_multiplier": 4,
        "per_device_train_batch_size": 1,
        "gradient_accumulation_steps": 8,
        "gradient_checkpointing": True,
        "dtype": "bfloat16",
        "load_in_4bit": False,
        "load_in_8bit": False,
        "optim": "adamw_8bit",
        "trainer": "unsloth",
        "enable_thinking": False,
        "save_steps": 50,
        "save_total_limit": 2,
        "logging_steps": 10,
        "warmup_steps": 10,
        "seed": 20261128,
        "fail_on_any_error": True,
    }


def write_config(path: Path | str | None = None) -> Path:
    """Write the config as deterministic UTF-8 JSON and return its path."""
    target = Path(path) if path is not None else CONFIG_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(build_config(), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=CONFIG_PATH,
                        help="where to write the JSON config")
    args = parser.parse_args()
    print(write_config(args.output))


if __name__ == "__main__":
    main()
