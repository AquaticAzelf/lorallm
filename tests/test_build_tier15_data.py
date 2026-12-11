"""Tests for scripts/build_tier15_data.py (Tier-15 merged dataset build)."""

import json
from pathlib import Path

from scripts.build_tier15_data import build

ROOT = Path(__file__).resolve().parents[1]


def test_tier15_counts():
    rows, config, stats = build()
    assert stats["base_train"] == 17227
    assert stats["extra_accepted"] == 26
    assert stats["extra_skipped_collisions"] == 24
    assert len(rows["train"]) == 17253
    assert config["counts"]["train"] == 17253
    assert config["counts"]["eval"] == 320


def test_tier15_held_out_copied_from_final_tier14():
    rows, _, _ = build()
    for name in ("eval", "general", "probe"):
        base = [json.loads(l) for l in (ROOT / "data" / "final_tier14" / f"{name}.jsonl")
                .read_text(encoding="utf-8").splitlines() if l.strip()]
        assert [r["text"] for r in rows[name]] == [r["text"] for r in base]


def test_tier15_masked_steps_formula():
    _, _, stats = build()
    assert stats["masked_examples"] == 19271
    assert stats["masked_steps"] == -(-stats["masked_examples"] // 16) * 2 == 2410


def test_tier15_teacher_rows_present():
    rows, _, _ = build()
    svg = [r for r in rows["train"] if r.get("source") == "nanbeige-svg-v1"]
    code = [r for r in rows["train"] if r.get("source") == "nanbeige-code-v3"]
    assert len(svg) + len(code) == 26
    assert len(svg) == 17
