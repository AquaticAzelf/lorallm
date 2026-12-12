"""Tests for scripts/build_tier4_arm.py (Tier-4 masked arm derivation)."""

from scripts.build_tier4_arm import (
    ARM_NAME,
    build_config,
    build_notebook,
    check_all,
)


def test_tier4_arm_config_values():
    config = build_config()
    assert config["name"] == f"kaggle_full_{ARM_NAME}"
    assert config["dataset"] == "data/final_tier4/train.jsonl"
    assert config["eval_dataset"] == "data/final_tier4/eval.jsonl"
    assert config["max_steps"] == 2074
    assert config["lora_rank"] == 16
    assert config["learning_rate"] == 5e-05


def test_tier4_arm_notebook_transforms():
    notebook = build_notebook()
    text = "\n".join(
        "".join(cell["source"]) if isinstance(cell["source"], list) else str(cell["source"])
        for cell in notebook["cells"]
    )
    assert f"kaggle_full_{ARM_NAME}" in text
    assert "data/final_tier4/train.jsonl" in text
    assert "require(len(records) == 15023" in text
    assert "len(rendered_texts) == 15023" in text
    assert "require(len(train_examples) == 16583" in text or "== 16583" in text
    assert "MAX_STEPS == 2074" in text
    for stale in ("1750", "14000", "13100", "data/final_v8/"):
        assert stale not in text, stale


def test_tier4_arm_files_in_sync():
    check_all()  # raises SystemExit(1) on drift
