"""Tests for scripts/build_tier19_data.py (Tier-19 merged dataset build)."""

import json
from pathlib import Path

from scripts.build_tier19_data import build

ROOT = Path(__file__).resolve().parents[1]


def test_tier19_counts():
    rows, config, stats = build()
    assert stats["base_train"] == 17427
    assert stats["extra_accepted"] == 115
    assert stats["extra_skipped_collisions"] == 0
    assert len(rows["train"]) == 17542
    assert config["counts"]["train"] == 17542
    assert config["counts"]["eval"] == 320


def test_tier19_held_out_copied_from_final_tier18():
    rows, _, _ = build()
    for name in ("eval", "general", "probe"):
        base = [json.loads(l) for l in (ROOT / "data" / "final_tier18" / f"{name}.jsonl")
                .read_text(encoding="utf-8").splitlines() if l.strip()]
        assert [r["text"] for r in rows[name]] == [r["text"] for r in base]


def test_tier19_masked_steps_formula():
    _, _, stats = build()
    assert stats["masked_examples"] == 19793
    assert stats["masked_steps"] == -(-stats["masked_examples"] // 16) * 2 == 2476


def test_tier19_doc_abstain_rows_present():
    rows, _, _ = build()
    doc = [r for r in rows["train"] if r.get("source") == "doc-abstain-programmatic-v1"]
    assert len(doc) == 115
    assert {r["slice"] for r in doc} <= {"long_doc_qa", "abstention", "mixed_calibration"}
