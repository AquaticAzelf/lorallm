"""Tests for scripts/build_tier4_data.py (Tier-4 merged dataset build)."""

import json
from pathlib import Path

from scripts.build_tier4_data import build

ROOT = Path(__file__).resolve().parents[1]


def test_tier4_counts():
    rows, config, stats = build()
    assert stats["base_train"] == 14934
    assert stats["extra_accepted"] == 89
    assert stats["extra_skipped_collisions"] == 25
    assert len(rows["train"]) == 15023
    assert config["counts"]["train"] == 15023
    assert config["counts"]["tools"] == 4584
    assert config["counts"]["eval"] == 320


def test_tier4_held_out_copied_from_final_tier3():
    rows, _, _ = build()
    for name in ("eval", "general", "probe"):
        base = [json.loads(l) for l in (ROOT / "data" / "final_tier3" / f"{name}.jsonl")
                .read_text(encoding="utf-8").splitlines() if l.strip()]
        assert [r["text"] for r in rows[name]] == [r["text"] for r in base]


def test_tier4_masked_steps_formula():
    _, _, stats = build()
    assert stats["masked_examples"] == 16583
    assert stats["masked_steps"] == -(-stats["masked_examples"] // 16) * 2 == 2074


def test_tier4_teacher_rows_present():
    rows, _, _ = build()
    teacher = [r for r in rows["train"] if r.get("source") == "nanbeige-teacher-v1"]
    assert len(teacher) == 89
    assert all(r["kind"] in ("math", "code") for r in teacher)
