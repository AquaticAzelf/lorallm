"""Tests for scripts/build_tier9_data.py (Tier-9 merged dataset build)."""

import json
from pathlib import Path

from scripts.build_tier9_data import build

ROOT = Path(__file__).resolve().parents[1]


def test_tier9_counts():
    rows, config, stats = build()
    assert stats["base_train"] == 15864
    assert stats["extra_accepted"] == 64
    assert stats["extra_skipped_collisions"] == 36
    assert len(rows["train"]) == 15928
    assert config["counts"]["train"] == 15928
    assert config["counts"]["eval"] == 320


def test_tier9_held_out_copied_from_final_tier8():
    rows, _, _ = build()
    for name in ("eval", "general", "probe"):
        base = [json.loads(l) for l in (ROOT / "data" / "final_tier8" / f"{name}.jsonl")
                .read_text(encoding="utf-8").splitlines() if l.strip()]
        assert [r["text"] for r in rows[name]] == [r["text"] for r in base]


def test_tier9_masked_steps_formula():
    _, _, stats = build()
    assert stats["masked_examples"] == 17814
    assert stats["masked_steps"] == -(-stats["masked_examples"] // 16) * 2 == 2228


def test_tier9_v2_rows_present():
    rows, _, _ = build()
    thinking = [r for r in rows["train"] if r.get("source") == "nanbeige-thinking-v2"]
    code = [r for r in rows["train"] if r.get("source") == "nanbeige-code-v2"]
    assert len(thinking) + len(code) == 64
    assert len(thinking) >= 50 and len(code) >= 10
