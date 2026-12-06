"""Build the v5 Kaggle full-run config (not submitted).

Derived from v4 with v5 dataset paths and 1,526 steps (12,200 / 16 x 2).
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

from scripts.dataset_v5_config import load_dataset_v5_config  # noqa: E402

CONFIG_PATH = ROOT / "configs" / "kaggle_full_v5.json"
TRAIN_REL = "data/final_v5/train.jsonl"
EVAL_REL = "data/final_v5/eval.jsonl"
EXPECTED_V5_STEPS = 1526


def build_full_config_v5() -> dict:
    cfg = load_dataset_v5_config()
    steps = math.ceil(cfg["counts"]["train"] / 16) * 2
    if steps != EXPECTED_V5_STEPS:
        raise ValueError(f"v5 step count drifted: {steps}")
    base = json.loads((ROOT / "configs" / "kaggle_full.json").read_text(encoding="utf-8"))
    base.update({
        "name": "kaggle_full_v5",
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
    })
    return base


def self_check_v5(cfg: dict) -> bool:
    if cfg["dataset"] != TRAIN_REL or cfg["eval_dataset"] != EVAL_REL:
        raise ValueError("v5 dataset paths drifted")
    if cfg["max_steps"] != EXPECTED_V5_STEPS:
        raise ValueError("v5 max_steps drifted")
    if cfg["epochs"] != 2 or cfg["lora_dropout"] != 0.05 or cfg["learning_rate"] != 5e-05:
        raise ValueError("v5 recipe drifted")
    if cfg["trainer"] != "unsloth" or cfg["load_in_4bit"] is not False:
        raise ValueError("v5 must use 16-bit LoRA on the frozen base")
    if cfg["enable_thinking"] is not False:
        raise ValueError("v5 must stay non-thinking")
    return True


def write_config(path: Path | None = None) -> Path:
    cfg = build_full_config_v5()
    self_check_v5(cfg)
    target = path or CONFIG_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(cfg, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return target


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check-only", action="store_true")
    args = ap.parse_args()
    cfg = build_full_config_v5()
    self_check_v5(cfg)
    if not args.check_only:
        print(f"WROTE {write_config()}")


if __name__ == "__main__":
    main()