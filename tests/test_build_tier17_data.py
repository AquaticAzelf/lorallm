"""Tests for scripts/build_tier17_data.py (Tier-17 merged dataset build)."""

import json
from pathlib import Path

from scripts.build_tier17_data import build

ROOT = Path(__file__).resolve().parents[1]


def test_tier17_counts():
    rows, config, stats = build()
    assert stats["base_train"] == 17344
    assert stats["extra_accepted"] == 58
    assert stats["extra_skipped_collisions"] == 0
    assert len(rows["train"]) == 17402
    assert config["counts"]["train"] == 17402
    assert config["counts"]["eval"] == 320


def test_tier17_held_out_copied_from_final_tier16():
    rows, _, _ = build()
    for name in ("eval", "general", "probe"):
        base = [json.loads(l) for l in (ROOT / "data" / "final_tier16" / f"{name}.jsonl")
                .read_text(encoding="utf-8").splitlines() if l.strip()]
        assert [r["text"] for r in rows[name]] == [r["text"] for r in base]


def test_tier17_masked_steps_formula():
    _, _, stats = build()
    assert stats["masked_examples"] == 19653
    assert stats["masked_steps"] == -(-stats["masked_examples"] // 16) * 2 == 2458


def test_tier17_terminal_rows_present():
    rows, _, _ = build()
    terminal = [r for r in rows["train"] if r.get("source") == "terminal-programmatic-v1"]
    assert len(terminal) == 58
    assert all(r["slice"] == "terminal_code" for r in terminal)
