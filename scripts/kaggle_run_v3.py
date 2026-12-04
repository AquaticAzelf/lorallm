"""Build the v3 Kaggle full-run config (not submitted).

Derived from the pinned v1 recipe with the v3 dataset paths, 2 epochs at
effective batch 16 (1,750 steps), LoRA r16/alpha32/dropout 0.05 and LR 5e-5.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.dataset_v3_config import load_dataset_v3_config  # noqa: E402

CONFIG_PATH = ROOT / "configs" / "kaggle_full_v3.json"
TRAIN_REL = "data/final_v3/train.jsonl"
EVAL_REL = "data/final_v3/eval.jsonl"
EXPECTED_V3_STEPS = 1750


def build_full_config_v3() -> dict:
    cfg = load_dataset_v3_config()
    train_rows = cfg["counts"]["train"]
    per_device = 2
    grad_accum = 8
    epochs = 2
    steps = math.ceil(train_rows / (per_device * grad_accum)) * epochs
    if steps != EXPECTED_V3_STEPS:
        raise ValueError(f"v3 step count drifted: {steps}")
    base = json.loads((ROOT / "configs" / "kaggle_full.json").read_text(encoding="utf-8"))
    base.update({
        "name": "kaggle_full_v3",
        "dataset": TRAIN_REL,
        "eval_dataset": EVAL_REL,
        "max_steps": steps,
        "epochs": epochs,
        "seed": cfg["train_seed"],
        "learning_rate": 5e-05,
        "lora_rank": 16,
        "lora_alpha": 32,
        "lora_dropout": 0.05,
        "save_steps": 175,
        "eval_steps": 175,
        "warmup_steps": 50,
    })
    return base


def self_check_v3(cfg: dict) -> bool:
    if cfg["dataset"] != TRAIN_REL or cfg["eval_dataset"] != EVAL_REL:
        raise ValueError("v3 dataset paths drifted")
    if cfg["max_steps"] != EXPECTED_V3_STEPS:
        raise ValueError("v3 max_steps drifted")
    if cfg["epochs"] != 2:
        raise ValueError("v3 must run 2 epochs")
    if cfg["lora_dropout"] != 0.05:
        raise ValueError("v3 LoRA dropout must be 0.05")
    if cfg["learning_rate"] != 5e-05:
        raise ValueError("v3 learning rate must be 5e-5")
    if cfg["trainer"] != "unsloth" or cfg["load_in_4bit"] is not False:
        raise ValueError("v3 must use 16-bit LoRA on the frozen base")
    if cfg["enable_thinking"] is not False:
        raise ValueError("v3 must stay non-thinking")
    return True


def write_config(path: Path | None = None) -> Path:
    cfg = build_full_config_v3()
    self_check_v3(cfg)
    target = path or CONFIG_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(cfg, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return target


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check-only", action="store_true")
    args = ap.parse_args()
    cfg = build_full_config_v3()
    self_check_v3(cfg)
    if not args.check_only:
        target = write_config()
        print(f"WROTE {target}")


if __name__ == "__main__":
    main()