"""Tests for scripts/build_tier8final_plus_arm.py."""

from scripts.build_tier8final_plus_arm import ARM_NAME, build_config, build_notebook, check_all


def test_plus_arm_config():
    c = build_config()
    assert c["name"] == f"kaggle_full_{ARM_NAME}"
    assert c["dataset"] == "data/final_tier8final_plus/train.jsonl"
    assert c["max_steps"] == 2420
    assert c["model"] == "Qwen/Qwen3.5-4B"


def test_plus_arm_notebook():
    nb = build_notebook()
    text = "\n".join("".join(s["source"]) if isinstance(s["source"], list) else str(s["source"]) for s in nb["cells"])
    assert "require(len(records) == 16881" in text
    assert "len(rendered_texts) == 16881" in text
    assert "== 19348" in text
    assert "MAX_STEPS == 2420" in text
    for stale in ("2414", "19312", "16845", "data/final_tier8final/train"):
        assert stale not in text, stale


def test_plus_arm_sync():
    check_all()
