"""Tests for scripts/build_tier13_data.py (Tier-13 merged dataset build)."""

import json
from pathlib import Path

from scripts.build_tier13_data import build

ROOT = Path(__file__).resolve().parents[1]


def test_tier13_counts():
    rows, config, stats = build()
    assert stats["base_train"] == 16872
    assert stats["extra_accepted"] == 69
    assert stats["extra_skipped_collisions"] == 0
    assert len(rows["train"]) == 16941
    assert config["counts"]["train"] == 16941
    assert config["counts"]["eval"] == 320


def test_tier13_held_out_copied_from_final_tier12():
    rows, _, _ = build()
    for name in ("eval", "general", "probe"):
        base = [json.loads(l) for l in (ROOT / "data" / "final_tier12" / f"{name}.jsonl")
                .read_text(encoding="utf-8").splitlines() if l.strip()]
        assert [r["text"] for r in rows[name]] == [r["text"] for r in base]


def test_tier13_masked_steps_formula():
    _, _, stats = build()
    assert stats["masked_examples"] == 18959
    assert stats["masked_steps"] == -(-stats["masked_examples"] // 16) * 2 == 2370


def test_tier13_openscad_rows_present():
    rows, _, _ = build()
    scad = [r for r in rows["train"] if r.get("source") == "openscad-programmatic-v1"]
    assert len(scad) == 69
    assert all(r["slice"] == "openscad_code" for r in scad)
