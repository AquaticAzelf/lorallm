"""Tests for scripts/build_tier22_data.py (Tier-22 merged dataset build)."""

import json
from pathlib import Path

from scripts.build_tier22_data import build

ROOT = Path(__file__).resolve().parents[1]


def test_tier22_counts():
    rows, config, stats = build()
    assert stats["base_train"] == 17694
    assert stats["extra_accepted"] == 59
    assert stats["extra_skipped_collisions"] == 0
    assert len(rows["train"]) == 17753
    assert config["counts"]["train"] == 17753
    assert config["counts"]["eval"] == 320


def test_tier22_held_out_copied_from_final_tier21():
    rows, _, _ = build()
    for name in ("eval", "general", "probe"):
        base = [json.loads(l) for l in (ROOT / "data" / "final_tier21" / f"{name}.jsonl")
                .read_text(encoding="utf-8").splitlines() if l.strip()]
        assert [r["text"] for r in rows[name]] == [r["text"] for r in base]


def test_tier22_masked_steps_formula():
    _, _, stats = build()
    assert stats["masked_examples"] == 20138
    assert stats["masked_steps"] == -(-stats["masked_examples"] // 16) * 2 == 2518


def test_tier22_frontend_rows_present():
    rows, _, _ = build()
    frontend = [r for r in rows["train"] if r.get("source") == "frontend-programmatic-v1"]
    assert len(frontend) == 59
    assert all(r["slice"] == "frontend_code" for r in frontend)
