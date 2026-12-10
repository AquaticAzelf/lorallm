"""Tests for scripts/build_tier5_data.py (Tier-5 merged dataset build)."""

import json
from pathlib import Path

from scripts.build_tier5_data import build

ROOT = Path(__file__).resolve().parents[1]


def test_tier5_counts():
    rows, config, stats = build()
    assert stats["base_train"] == 15023
    assert stats["extra_accepted"] == 94
    assert stats["extra_skipped_collisions"] == 7
    assert len(rows["train"]) == 15117
    assert config["counts"]["train"] == 15117
    assert config["counts"]["tools"] == 4584
    assert config["counts"]["eval"] == 320


def test_tier5_held_out_copied_from_final_tier4():
    rows, _, _ = build()
    for name in ("eval", "general", "probe"):
        base = [json.loads(l) for l in (ROOT / "data" / "final_tier4" / f"{name}.jsonl")
                .read_text(encoding="utf-8").splitlines() if l.strip()]
        assert [r["text"] for r in rows[name]] == [r["text"] for r in base]


def test_tier5_masked_steps_formula():
    _, _, stats = build()
    assert stats["masked_examples"] == 16677
    assert stats["masked_steps"] == -(-stats["masked_examples"] // 16) * 2 == 2086


def test_tier5_new_rows_present():
    rows, _, _ = build()
    thinking = [r for r in rows["train"] if r.get("source") == "nanbeige-thinking-v1"]
    if_rows = [r for r in rows["train"] if r.get("kind") == "if"]
    assert len(thinking) + len(if_rows) == 94
    assert all("<think>\n" in r["text"] and "</think>" in r["text"] for r in thinking)
