"""Tests for scripts/build_tier21_data.py (Tier-21 merged dataset build)."""

import json
from pathlib import Path

from scripts.build_tier21_data import build

ROOT = Path(__file__).resolve().parents[1]


def test_tier21_counts():
    rows, config, stats = build()
    assert stats["base_train"] == 17626
    assert stats["extra_accepted"] == 68
    assert stats["extra_skipped_collisions"] == 0
    assert len(rows["train"]) == 17694
    assert config["counts"]["train"] == 17694
    assert config["counts"]["eval"] == 320


def test_tier21_held_out_copied_from_final_tier20():
    rows, _, _ = build()
    for name in ("eval", "general", "probe"):
        base = [json.loads(l) for l in (ROOT / "data" / "final_tier20" / f"{name}.jsonl")
                .read_text(encoding="utf-8").splitlines() if l.strip()]
        assert [r["text"] for r in rows[name]] == [r["text"] for r in base]


def test_tier21_masked_steps_formula():
    _, _, stats = build()
    assert stats["masked_examples"] == 20079
    assert stats["masked_steps"] == -(-stats["masked_examples"] // 16) * 2 == 2510


def test_tier21_new_sources_present():
    rows, _, _ = build()
    agentic = [r for r in rows["train"] if r.get("source") == "agentic-v3-programmatic"]
    selfthink = [r for r in rows["train"] if r.get("source") == "self-thinking-v2"]
    assert (len(agentic), len(selfthink)) == (45, 23)
