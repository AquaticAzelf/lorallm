"""Tests for scripts/build_v9_4b_data.py (merged Tier-2 dataset build)."""

from scripts.build_v9_4b_data import build


def test_merged_counts_and_sections():
    rows, config, stats = build()
    assert stats["base_train"] == 13100
    assert stats["seed_accepted"] == 990
    assert stats["seed_skipped_collisions"] == 0
    assert len(rows["train"]) == 14090
    assert config["counts"]["train"] == 14090
    assert config["counts"]["general"] == 4750
    assert config["counts"]["tools"] == 3740
    assert config["counts"]["eval"] == 320


def test_held_out_copied_from_final_v8():
    import json
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    rows, _, _ = build()
    for name in ("eval", "general", "probe"):
        base = [json.loads(l) for l in (root / "data" / "final_v8" / f"{name}.jsonl")
                .read_text(encoding="utf-8").splitlines() if l.strip()]
        assert [r["text"] for r in rows[name]] == [r["text"] for r in base]


def test_masked_steps_formula():
    _, _, stats = build()
    assert stats["masked_examples"] == 15650
    assert stats["masked_steps"] == -(-stats["masked_examples"] // 16) * 2 == 1958


def test_seed_rows_present_with_tool_field():
    rows, _, _ = build()
    seed = [r for r in rows["train"] if str(r.get("source", "")).startswith("frontier-seed")]
    assert len(seed) == 990
    tool_rows = [r for r in seed if r.get("section") == "tools"]
    assert all("tool" in r for r in tool_rows)
