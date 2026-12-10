"""Tests for scripts/build_tier12_data.py (Tier-12 merged dataset build)."""

import json
from pathlib import Path

from scripts.build_tier12_data import build

ROOT = Path(__file__).resolve().parents[1]


def test_tier12_counts():
    rows, config, stats = build()
    assert stats["base_train"] == 16768
    assert stats["extra_accepted"] == 104
    assert stats["extra_skipped_collisions"] == 0
    assert len(rows["train"]) == 16872
    assert config["counts"]["train"] == 16872
    assert config["counts"]["eval"] == 320


def test_tier12_held_out_copied_from_final_tier11():
    rows, _, _ = build()
    for name in ("eval", "general", "probe"):
        base = [json.loads(l) for l in (ROOT / "data" / "final_tier11" / f"{name}.jsonl")
                .read_text(encoding="utf-8").splitlines() if l.strip()]
        assert [r["text"] for r in rows[name]] == [r["text"] for r in base]


def test_tier12_masked_steps_formula():
    _, _, stats = build()
    assert stats["masked_examples"] == 18890
    assert stats["masked_steps"] == -(-stats["masked_examples"] // 16) * 2 == 2362


def test_tier12_new_sources_present():
    rows, _, _ = build()
    html = [r for r in rows["train"] if r.get("source") == "html-programmatic-v1"]
    agentic = [r for r in rows["train"] if r.get("source") == "agentic-programmatic-v1"]
    selfthink = [r for r in rows["train"] if r.get("source") == "self-thinking-v1"]
    assert (len(html), len(agentic), len(selfthink)) == (29, 66, 9)
