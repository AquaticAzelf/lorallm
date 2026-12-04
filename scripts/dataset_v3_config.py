"""Pinned dataset-v3 configuration for the capability-upgrade rebuild."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT / "configs" / "dataset_v3.json"

EXPECTED_V3 = {
    "general": 4900,
    "identity": 1700,
    "tools": 2900,
    "reasoning": 1600,
    "capability": 1100,
    "instruction": 900,
    "truthful": 900,
    "train": 14000,
    "eval": 140,
}

SLICE_KEYS = {
    "general_buckets": "general",
    "identity_slices": "identity",
    "tool_slices": "tools",
    "reasoning_slices": "reasoning",
    "capability_sources": "capability",
    "instruction_slices": "instruction",
    "truthful_slices": "truthful",
    "eval_buckets": "eval",
}

TRAIN_SECTIONS = (
    "general",
    "identity",
    "tools",
    "reasoning",
    "capability",
    "instruction",
    "truthful",
)


def load_dataset_v3_config(root: Path | str | None = None) -> dict:
    """Load and sanity-check the pinned v3 dataset config."""
    path = Path(root) / "configs" / "dataset_v3.json" if root else CONFIG_PATH
    cfg = json.loads(path.read_text(encoding="utf-8"))
    if cfg["counts"] != EXPECTED_V3:
        raise ValueError(f"v3 counts drifted: {cfg['counts']}")
    if set(cfg["sections"]) & set(cfg["forbidden_sections"]):
        raise ValueError("forbidden section present in v3 dataset")
    for key, section in SLICE_KEYS.items():
        if sum(cfg[key].values()) != cfg["counts"][section]:
            raise ValueError(f"{key} does not sum to {section}")
    train_total = sum(cfg["counts"][section] for section in TRAIN_SECTIONS)
    if train_total != cfg["counts"]["train"]:
        raise ValueError(f"training sections sum to {train_total}, expected {cfg['counts']['train']}")
    return cfg