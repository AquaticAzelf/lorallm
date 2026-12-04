"""Dataset v2 assertions — general, identity, tools, eval, assembly."""

import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


def load_jsonl(path):
    full = Path(path)
    if not full.is_absolute():
        full = ROOT / full
    with full.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def test_dataset_v2_config_counts():
    from scripts.dataset_v2_config import EXPECTED_V2, load_dataset_v2_config

    cfg = load_dataset_v2_config()
    assert cfg["counts"] == EXPECTED_V2


def test_dataset_v2_config_forbids_refusal_sections():
    from scripts.dataset_v2_config import load_dataset_v2_config

    cfg = load_dataset_v2_config()
    assert "boundary" not in cfg["sections"]
    assert "compliance" not in cfg["sections"]