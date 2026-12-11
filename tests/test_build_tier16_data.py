"""Tests for scripts/build_tier16_data.py (Tier-16 merged dataset build)."""

import json
from pathlib import Path

from scripts.build_tier16_data import build

ROOT = Path(__file__).resolve().parents[1]


def test_tier16_counts():
    rows, config, stats = build()
    assert stats["base_train"] == 17253
    assert stats["extra_accepted"] == 91
    assert stats["extra_skipped_collisions"] == 0
    assert len(rows["train"]) == 17344
    assert config["counts"]["train"] == 17344
    assert config["counts"]["eval"] == 320


def test_tier16_held_out_copied_from_final_tier15():
    rows, _, _ = build()
    for name in ("eval", "general", "probe"):
        base = [json.loads(l) for l in (ROOT / "data" / "final_tier15" / f"{name}.jsonl")
                .read_text(encoding="utf-8").splitlines() if l.strip()]
        assert [r["text"] for r in rows[name]] == [r["text"] for r in base]


def test_tier16_masked_steps_formula():
    _, _, stats = build()
    assert stats["masked_examples"] == 19504
    assert stats["masked_steps"] == -(-stats["masked_examples"] // 16) * 2 == 2438


def test_tier16_agentic_rows_present():
    rows, _, _ = build()
    agentic = [r for r in rows["train"] if r.get("source") == "agentic-v2-programmatic"]
    assert len(agentic) == 91
    assert {r["slice"] for r in agentic} <= {"multi_part", "multi_turn_memory"}
