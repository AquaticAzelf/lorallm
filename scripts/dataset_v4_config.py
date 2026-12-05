"""Pinned dataset-v4 configuration (correction + tool reliability focus)."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT / "configs" / "dataset_v4.json"

EXPECTED_V4 = {
    "general": 4900,
    "identity": 1800,
    "tools": 3500,
    "reasoning": 1600,
    "capability": 1100,
    "instruction": 900,
    "truthful": 900,
    "train": 14700,
    "eval": 140,
}

SLICE_KEYS = {
    "identity_slices": "identity",
    "tool_slices": "tools",
    "eval_buckets": "eval",
}

TRAIN_SECTIONS = (
    "general", "identity", "tools", "reasoning", "capability", "instruction", "truthful"
)


def load_dataset_v4_config(root: Path | str | None = None) -> dict:
    """Load and sanity-check the pinned v4 dataset config."""
    path = Path(root) / "configs" / "dataset_v4.json" if root else CONFIG_PATH
    cfg = json.loads(path.read_text(encoding="utf-8"))
    if cfg["counts"] != EXPECTED_V4:
        raise ValueError(f"v4 counts drifted: {cfg['counts']}")
    if set(cfg["sections"]) & set(cfg["forbidden_sections"]):
        raise ValueError("forbidden section present in v4 dataset")
    for key, section in SLICE_KEYS.items():
        if sum(cfg[key].values()) != cfg["counts"][section]:
            raise ValueError(f"{key} does not sum to {section}")
    if sum(cfg["counts"][s] for s in TRAIN_SECTIONS) != cfg["counts"]["train"]:
        raise ValueError("training sections do not sum to train count")
    return cfg