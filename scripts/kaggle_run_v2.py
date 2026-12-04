"""Build the v2 Kaggle full-run config (not submitted).

A v2-specific builder so the v1 config, notebooks and their tests stay
untouched. The dataset is data/final_v2; step count is derived from 11,500
rows at effective batch 16 over 3 epochs.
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

from scripts.dataset_v2_config import load_dataset_v2_config  # noqa: E402

CONFIG_PATH = ROOT / "configs" / "kaggle_full_v2.json"
TRAIN_REL = "data/final_v2/train.jsonl"
EVAL_REL = "data/final_v2/eval.jsonl"
EXPECTED_V2_STEPS = 2157


def build_full_config_v2() -> dict:
    cfg = load_dataset_v2_config()
    train_rows = cfg["counts"]["train"]
    per_device = 2
    grad_accum = 8
    epochs = 3
    steps = math.ceil(train_rows / (per_device * grad_accum)) * epochs
    if steps != EXPECTED_V2_STEPS:
        raise ValueError(f"v2 step count drifted: {steps}")
    base = json.loads((ROOT / "configs" / "kaggle_full.json").read_text(encoding="utf-8"))
    base.update({
        "name": "kaggle_full_v2",
        "dataset": TRAIN_REL,
        "eval_dataset": EVAL_REL,
        "max_steps": steps,
        "epochs": epochs,
        "seed": cfg["train_seed"],
        "learning_rate": 2e-05,
        "lora_rank": 16,
        "lora_alpha": 32,
        "lora_dropout": 0.0,
    })
    return base


def self_check_v2(cfg: dict) -> bool:
    if cfg["dataset"] != TRAIN_REL or cfg["eval_dataset"] != EVAL_REL:
        raise ValueError("v2 dataset paths drifted")
    if cfg["max_steps"] != EXPECTED_V2_STEPS:
        raise ValueError("v2 max_steps drifted")
    if cfg["trainer"] != "unsloth" or cfg["load_in_4bit"] is not False:
        raise ValueError("v2 must use 16-bit LoRA on the frozen base")
    if cfg["enable_thinking"] is not False:
        raise ValueError("v2 must stay non-thinking")
    return True


def write_config(path: Path | None = None) -> Path:
    cfg = build_full_config_v2()
    self_check_v2(cfg)
    target = path or CONFIG_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(cfg, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return target


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check-only", action="store_true")
    args = ap.parse_args()
    cfg = build_full_config_v2()
    self_check_v2(cfg)
    if not args.check_only:
        target = write_config()
        print(f"WROTE {target}")


if __name__ == "__main__":
    main()