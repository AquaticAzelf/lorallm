"""Tests for scripts/build_tier7_data.py (Tier-7 merged dataset build)."""

import json
from pathlib import Path

from scripts.build_tier7_data import build

ROOT = Path(__file__).resolve().parents[1]


def test_tier7_counts():
    rows, config, stats = build()
    assert stats["base_train"] == 15277
    assert stats["extra_accepted"] == 443
    assert stats["extra_skipped_collisions"] == 0
    assert len(rows["train"]) == 15720
    assert config["counts"]["train"] == 15720
    assert config["counts"]["tools"] == 4584 + 100
    assert config["counts"]["eval"] == 320


def test_tier7_held_out_copied_from_final_tier6():
    rows, _, _ = build()
    for name in ("eval", "general", "probe"):
        base = [json.loads(l) for l in (ROOT / "data" / "final_tier6" / f"{name}.jsonl")
                .read_text(encoding="utf-8").splitlines() if l.strip()]
        assert [r["text"] for r in rows[name]] == [r["text"] for r in base]


def test_tier7_masked_steps_formula():
    _, _, stats = build()
    assert stats["masked_examples"] == 17606
    assert stats["masked_steps"] == -(-stats["masked_examples"] // 16) * 2 == 2202


def test_tier7_extra_sources_present():
    rows, _, _ = build()
    multiturn = [r for r in rows["train"] if r.get("source") == "multiturn-programmatic-v1"]
    multilingual = [r for r in rows["train"] if r.get("source") == "multilingual-seed-v1"]
    assert len(multiturn) == 143
    assert len(multilingual) == 300
    assert all(r["slice"] == "multi_turn_memory" for r in multiturn)
