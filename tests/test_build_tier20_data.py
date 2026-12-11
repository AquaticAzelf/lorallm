"""Tests for scripts/build_tier20_data.py (Tier-20 merged dataset build)."""

import json
from pathlib import Path

from scripts.build_tier20_data import build

ROOT = Path(__file__).resolve().parents[1]


def test_tier20_counts():
    rows, config, stats = build()
    assert stats["base_train"] == 17542
    assert stats["extra_accepted"] == 84
    assert stats["extra_skipped_collisions"] == 0
    assert len(rows["train"]) == 17626
    assert config["counts"]["train"] == 17626
    assert config["counts"]["eval"] == 320


def test_tier20_held_out_copied_from_final_tier19():
    rows, _, _ = build()
    for name in ("eval", "general", "probe"):
        base = [json.loads(l) for l in (ROOT / "data" / "final_tier19" / f"{name}.jsonl")
                .read_text(encoding="utf-8").splitlines() if l.strip()]
        assert [r["text"] for r in rows[name]] == [r["text"] for r in base]


def test_tier20_masked_steps_formula():
    _, _, stats = build()
    assert stats["masked_examples"] == 19908
    assert stats["masked_steps"] == -(-stats["masked_examples"] // 16) * 2 == 2490


def test_tier20_new_sources_present():
    rows, _, _ = build()
    # terminal_v2 rows share the v1 source/slice stamps: 58 (v1) + 22 (v2).
    terminal = [r for r in rows["train"] if r.get("source") == "terminal-programmatic-v1"
                and r.get("slice") == "terminal_code"]
    repo2 = [r for r in rows["train"] if r.get("source") == "repo-programmatic-v2"]
    assert len(terminal) == 80
    assert len(repo2) == 62
