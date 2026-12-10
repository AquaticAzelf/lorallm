"""Tests for scripts/build_tier10_data.py (Tier-10 merged dataset build)."""

import json
from pathlib import Path

from scripts.build_tier10_data import build

ROOT = Path(__file__).resolve().parents[1]


def test_tier10_counts():
    rows, config, stats = build()
    assert stats["base_train"] == 15928
    assert stats["extra_accepted"] == 266
    assert stats["extra_skipped_collisions"] == 0
    assert len(rows["train"]) == 16194
    assert config["counts"]["train"] == 16194
    assert config["counts"]["eval"] == 320


def test_tier10_held_out_copied_from_final_tier9():
    rows, _, _ = build()
    for name in ("eval", "general", "probe"):
        base = [json.loads(l) for l in (ROOT / "data" / "final_tier9" / f"{name}.jsonl")
                .read_text(encoding="utf-8").splitlines() if l.strip()]
        assert [r["text"] for r in rows[name]] == [r["text"] for r in base]


def test_tier10_masked_steps_formula():
    _, _, stats = build()
    assert stats["masked_examples"] == 18080
    assert stats["masked_steps"] == -(-stats["masked_examples"] // 16) * 2 == 2260


def test_tier10_new_sources_present():
    rows, _, _ = build()
    svg = [r for r in rows["train"] if r.get("source") == "svg-programmatic-v1"]
    threejs = [r for r in rows["train"] if r.get("source") == "threejs-programmatic-v1"]
    ttool = [r for r in rows["train"] if r.get("source") == "thinking-tool-v1"]
    assert len(svg) == 134
    assert len(threejs) == 44
    assert len(ttool) == 88
