"""Tests for scripts/build_tier3_data.py (Tier-3 merged dataset build)."""

import json
from pathlib import Path

from scripts.build_tier3_data import build

ROOT = Path(__file__).resolve().parents[1]


def test_tier3_counts_and_sections():
    rows, config, stats = build()
    assert stats["base_train"] == 14090
    assert stats["extra_accepted"] == 844
    assert stats["extra_skipped_collisions"] == 0
    assert len(rows["train"]) == 14934
    assert config["counts"]["train"] == 14934
    assert config["counts"]["tools"] == 3740 + 844
    assert config["counts"]["eval"] == 320


def test_tier3_held_out_copied_from_final_v9_4b():
    rows, _, _ = build()
    for name in ("eval", "general", "probe"):
        base = [json.loads(l) for l in (ROOT / "data" / "final_v9_4b" / f"{name}.jsonl")
                .read_text(encoding="utf-8").splitlines() if l.strip()]
        assert [r["text"] for r in rows[name]] == [r["text"] for r in base]


def test_tier3_masked_steps_formula():
    _, _, stats = build()
    assert stats["masked_examples"] == 16494
    assert stats["masked_steps"] == -(-stats["masked_examples"] // 16) * 2 == 2062


def test_tier3_extra_sources_present():
    rows, _, _ = build()
    train = rows["train"]
    selfgen = [r for r in train if r.get("source") == "selfgen-v1"]
    seedv3 = [r for r in train if str(r.get("source", "")).startswith("selfmod-seed-v3")]
    assert len(selfgen) == 94
    assert len(seedv3) == 750
    assert all(r.get("section") == "tools" and "tool" in r for r in selfgen + seedv3)
