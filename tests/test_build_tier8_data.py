"""Tests for scripts/build_tier8_data.py (Tier-8 merged dataset build)."""

import json
from pathlib import Path

from scripts.build_tier8_data import build

ROOT = Path(__file__).resolve().parents[1]


def test_tier8_counts():
    rows, config, stats = build()
    assert stats["base_train"] == 15720
    assert stats["extra_accepted"] == 144
    assert stats["extra_skipped_collisions"] == 0
    assert len(rows["train"]) == 15864
    assert config["counts"]["train"] == 15864
    assert config["counts"]["eval"] == 320


def test_tier8_held_out_copied_from_final_tier7():
    rows, _, _ = build()
    for name in ("eval", "general", "probe"):
        base = [json.loads(l) for l in (ROOT / "data" / "final_tier7" / f"{name}.jsonl")
                .read_text(encoding="utf-8").splitlines() if l.strip()]
        assert [r["text"] for r in rows[name]] == [r["text"] for r in base]


def test_tier8_masked_steps_formula():
    _, _, stats = build()
    assert stats["masked_examples"] == 17750
    assert stats["masked_steps"] == -(-stats["masked_examples"] // 16) * 2 == 2220


def test_tier8_programmatic_if_rows_present():
    rows, _, _ = build()
    prog = [r for r in rows["train"] if r.get("source") == "programmatic-if-v1"]
    assert len(prog) == 144
    assert all(r["slice"] == "strict_format" for r in prog)
