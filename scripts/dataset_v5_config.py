"""Pinned dataset-v5 configuration (diversity-first rebuild)."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT / "configs" / "dataset_v5.json"

EXPECTED_V5 = {
    "general": 3000, "identity": 1500, "tools": 4000, "reasoning": 1200,
    "capability": 1000, "instruction": 800, "truthful": 700,
    "train": 12200, "eval": 140,
}
SLICE_KEYS = {"identity_slices": "identity", "tool_slices": "tools", "eval_buckets": "eval"}
TRAIN_SECTIONS = ("general", "identity", "tools", "reasoning", "capability",
                  "instruction", "truthful")


def load_dataset_v5_config(root: Path | str | None = None) -> dict:
    """Load and sanity-check the pinned v5 dataset config."""
    path = Path(root) / "configs" / "dataset_v5.json" if root else CONFIG_PATH
    cfg = json.loads(path.read_text(encoding="utf-8"))
    if cfg["counts"] != EXPECTED_V5:
        raise ValueError(f"v5 counts drifted: {cfg['counts']}")
    if set(cfg["sections"]) & set(cfg["forbidden_sections"]):
        raise ValueError("forbidden section present in v5 dataset")
    for key, section in SLICE_KEYS.items():
        if sum(cfg[key].values()) != cfg["counts"][section]:
            raise ValueError(f"{key} does not sum to {section}")
    if sum(cfg["counts"][s] for s in TRAIN_SECTIONS) != cfg["counts"]["train"]:
        raise ValueError("training sections do not sum to train count")
    return cfg