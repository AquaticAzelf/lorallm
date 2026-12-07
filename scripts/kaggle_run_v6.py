"""Build the v6 Kaggle full-run config (not submitted).

Derived from v5 with v6 dataset paths and 1,538 steps (12,300 / 16 x 2).
Checkpoint selection is by local generation gates after the run, so the trainer
keeps all five checkpoints instead of loading the best one by eval_loss.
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

from scripts.dataset_v6_config import load_dataset_v6_config  # noqa: E402

CONFIG_PATH = ROOT / "configs" / "kaggle_full_v6.json"
TRAIN_REL = "data/final_v6/train.jsonl"
EVAL_REL = "data/final_v6/eval.jsonl"
EXPECTED_V6_STEPS = 1538


def build_full_config_v6() -> dict:
    cfg = load_dataset_v6_config()
    steps = math.ceil(cfg["counts"]["train"] / 16) * 2
    if steps != EXPECTED_V6_STEPS:
        raise ValueError(f"v6 step count drifted: {steps}")
    base = json.loads((ROOT / "configs" / "kaggle_full.json").read_text(encoding="utf-8"))
    base.update({
        "name": "kaggle_full_v6",
        "dataset": TRAIN_REL,
        "eval_dataset": EVAL_REL,
        "max_steps": steps,
        "epochs": 2,
        "seed": cfg["train_seed"],
        "learning_rate": 5e-05,
        "lora_rank": 16,
        "lora_alpha": 32,
        "lora_dropout": 0.05,
        "save_steps": 175,
        "eval_steps": 175,
        "warmup_steps": 50,
        "load_best_model_at_end": False,
    })
    return base


def self_check_v6(cfg: dict) -> bool:
    if cfg["dataset"] != TRAIN_REL or cfg["eval_dataset"] != EVAL_REL:
        raise ValueError("v6 dataset paths drifted")
    if cfg["max_steps"] != EXPECTED_V6_STEPS:
        raise ValueError("v6 max_steps drifted")
    if cfg["epochs"] != 2 or cfg["lora_dropout"] != 0.05 or cfg["learning_rate"] != 5e-05:
        raise ValueError("v6 recipe drifted")
    if cfg["trainer"] != "unsloth" or cfg["load_in_4bit"] is not False:
        raise ValueError("v6 must use 16-bit LoRA on the frozen base")
    if cfg["enable_thinking"] is not False:
        raise ValueError("v6 must stay non-thinking")
    if cfg["load_best_model_at_end"] is not False:
        raise ValueError("v6 must keep checkpoints for gate-based selection")
    return True


def write_config(path: Path | None = None) -> Path:
    cfg = build_full_config_v6()
    self_check_v6(cfg)
    target = path or CONFIG_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(cfg, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return target


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check-only", action="store_true")
    args = ap.parse_args()
    cfg = build_full_config_v6()
    self_check_v6(cfg)
    if not args.check_only:
        print(f"WROTE {write_config()}")


if __name__ == "__main__":
    main()
