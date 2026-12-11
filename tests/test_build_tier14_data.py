"""Tests for scripts/build_tier14_data.py (Tier-14 merged dataset build)."""

import json
from pathlib import Path

from scripts.build_tier14_data import build

ROOT = Path(__file__).resolve().parents[1]


def test_tier14_counts():
    rows, config, stats = build()
    assert stats["base_train"] == 16941
    assert stats["extra_accepted"] == 286
    assert stats["extra_skipped_collisions"] == 0
    assert len(rows["train"]) == 17227
    assert config["counts"]["train"] == 17227
    assert config["counts"]["eval"] == 320


def test_tier14_held_out_copied_from_final_tier13():
    rows, _, _ = build()
    for name in ("eval", "general", "probe"):
        base = [json.loads(l) for l in (ROOT / "data" / "final_tier13" / f"{name}.jsonl")
                .read_text(encoding="utf-8").splitlines() if l.strip()]
        assert [r["text"] for r in rows[name]] == [r["text"] for r in base]


def test_tier14_masked_steps_formula():
    _, _, stats = build()
    assert stats["masked_examples"] == 19245
    assert stats["masked_steps"] == -(-stats["masked_examples"] // 16) * 2 == 2406


def test_tier14_new_sources_present():
    rows, _, _ = build()
    constructed = [r for r in rows["train"] if r.get("source") == "constructed-thinking-v1"]
    mpl = [r for r in rows["train"] if r.get("source") == "matplotlib-programmatic-v1"]
    arabic = [r for r in rows["train"] if r.get("source") == "multilingual-seed-v1"
              and r.get("slice") == "multilingual_ar"]
    assert (len(constructed), len(mpl), len(arabic)) == (76, 60, 150)
