"""Tests for scripts/build_tier11_data.py (Tier-11 merged dataset build)."""

import json
from pathlib import Path

from scripts.build_tier11_data import build

ROOT = Path(__file__).resolve().parents[1]


def test_tier11_counts():
    rows, config, stats = build()
    assert stats["base_train"] == 16194
    assert stats["extra_accepted"] == 574
    assert stats["extra_skipped_collisions"] == 2
    assert len(rows["train"]) == 16768
    assert config["counts"]["train"] == 16768
    assert config["counts"]["eval"] == 320


def test_tier11_held_out_copied_from_final_tier10():
    rows, _, _ = build()
    for name in ("eval", "general", "probe"):
        base = [json.loads(l) for l in (ROOT / "data" / "final_tier10" / f"{name}.jsonl")
                .read_text(encoding="utf-8").splitlines() if l.strip()]
        assert [r["text"] for r in rows[name]] == [r["text"] for r in base]


def test_tier11_masked_steps_formula():
    _, _, stats = build()
    assert stats["masked_examples"] == 18654
    assert stats["masked_steps"] == -(-stats["masked_examples"] // 16) * 2 == 2332


def test_tier11_overnight_sources_present():
    rows, _, _ = build()
    sources = {r.get("source") for r in rows["train"]}
    assert {"sql-programmatic-v1", "mermaid-programmatic-v1", "svg-programmatic-v2",
            "threejs-programmatic-v2", "multilingual-seed-v2",
            "nanbeige-thinking-v3"} <= sources
    xl = [r for r in rows["train"] if r.get("source") == "longctx-xl-v1"]
    assert xl == []  # XL rows deliberately excluded (future 4K/8K arm)
