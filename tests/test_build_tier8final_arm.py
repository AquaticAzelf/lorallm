"""Tests for scripts/build_tier8final_arm.py (Tier-8final all-stack arm)."""

from scripts.build_tier8final_arm import ARM_NAME, build_config, build_notebook, check_all


def test_tier8final_arm_config_values():
    config = build_config()
    assert config["name"] == f"kaggle_full_{ARM_NAME}"
    assert config["dataset"] == "data/final_tier8final/train.jsonl"
    assert config["eval_dataset"] == "data/final_tier8final/eval.jsonl"
    assert config["max_steps"] == 2414
    assert config["lora_rank"] == 16
    assert config["learning_rate"] == 5e-05


def test_tier8final_arm_notebook_transforms():
    notebook = build_notebook()
    text = "\n".join(
        "".join(c["source"]) if isinstance(c["source"], list) else str(c["source"])
        for c in notebook["cells"]
    )
    assert f"kaggle_full_{ARM_NAME}" in text
    assert "data/final_tier8final/train.jsonl" in text
    assert "require(len(records) == 16845" in text
    assert "len(rendered_texts) == 16845" in text
    assert "== 19312" in text
    assert "MAX_STEPS == 2414" in text
    for stale in ("2086", "16677", "15117", "data/final_tier5/"):
        assert stale not in text, stale


def test_tier8final_arm_files_in_sync():
    check_all()
