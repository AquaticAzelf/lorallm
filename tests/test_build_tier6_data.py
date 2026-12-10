"""Tests for scripts/build_tier6_data.py (Tier-6 merged dataset build)."""

import json
from pathlib import Path

from scripts.build_tier6_data import build

ROOT = Path(__file__).resolve().parents[1]


def test_tier6_counts():
    rows, config, stats = build()
    assert stats["base_train"] == 15117
    assert stats["extra_accepted"] == 160
    assert stats["extra_skipped_collisions"] == 0
    assert len(rows["train"]) == 15277
    assert config["counts"]["train"] == 15277
    assert config["counts"]["eval"] == 320


def test_tier6_held_out_copied_from_final_tier5():
    rows, _, _ = build()
    for name in ("eval", "general", "probe"):
        base = [json.loads(l) for l in (ROOT / "data" / "final_tier5" / f"{name}.jsonl")
                .read_text(encoding="utf-8").splitlines() if l.strip()]
        assert [r["text"] for r in rows[name]] == [r["text"] for r in base]


def test_tier6_masked_steps_formula():
    _, _, stats = build()
    assert stats["masked_examples"] == 16837
    assert stats["masked_steps"] == -(-stats["masked_examples"] // 16) * 2 == 2106


def test_tier6_longctx_rows_present():
    rows, _, _ = build()
    longctx = [r for r in rows["train"] if r.get("source") == "longctx-programmatic-v1"]
    assert len(longctx) == 160
    assert all(r["slice"] == "long_context" for r in longctx)
