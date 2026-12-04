"""Pinned dataset-v2 configuration for the companion rebuild."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT / "configs" / "dataset_v2.json"

EXPECTED_V2 = {
    "general": 7800,
    "identity": 1300,
    "tools": 2400,
    "train": 11500,
    "eval": 140,
}


def load_dataset_v2_config(root: Path | str | None = None) -> dict:
    """Load and sanity-check the pinned v2 dataset config."""
    path = Path(root) / "configs" / "dataset_v2.json" if root else CONFIG_PATH
    cfg = json.loads(path.read_text(encoding="utf-8"))
    if cfg["counts"] != EXPECTED_V2:
        raise ValueError(f"v2 counts drifted: {cfg['counts']}")
    if set(cfg["sections"]) & set(cfg["forbidden_sections"]):
        raise ValueError("forbidden section present in v2 dataset")
    sections = {
        "general_buckets": "general",
        "identity_slices": "identity",
        "tool_slices": "tools",
        "eval_buckets": "eval",
    }
    for key, section in sections.items():
        if sum(cfg[key].values()) != cfg["counts"][section]:
            raise ValueError(f"{key} does not sum to {section}")
    return cfg