"""Tests for scripts/build_tier6b_arm.py (Tier-6b masked arm derivation)."""

from scripts.build_tier6b_arm import (
    ARM_NAME,
    build_config,
    build_notebook,
    check_all,
)


def test_tier6b_arm_config_values():
    config = build_config()
    assert config["name"] == f"kaggle_full_{ARM_NAME}"
    assert config["dataset"] == "data/final_tier6b/train.jsonl"
    assert config["eval_dataset"] == "data/final_tier6b/eval.jsonl"
    assert config["max_steps"] == 2158
    assert config["lora_rank"] == 16
    assert config["learning_rate"] == 5e-05


def test_tier6b_arm_notebook_transforms():
    notebook = build_notebook()
    text = "\n".join(
        "".join(cell["source"]) if isinstance(cell["source"], list) else str(cell["source"])
        for cell in notebook["cells"]
    )
    assert f"kaggle_full_{ARM_NAME}" in text
    assert "data/final_tier6b/train.jsonl" in text
    assert "require(len(records) == 15700" in text
    assert "len(rendered_texts) == 15700" in text
    assert "== 17260" in text
    assert "MAX_STEPS == 2158" in text
    for stale in ("2086", "16677", "15117", "data/final_tier5/"):
        assert stale not in text, stale


def test_tier6b_arm_files_in_sync():
    check_all()  # raises SystemExit(1) on drift
