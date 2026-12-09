"""Tests for scripts/derive_run.py (pure, no GPU)."""

from scripts.derive_run import _cast, derive


def test_cast_types():
    assert _cast("64") == 64
    assert _cast("2e-4") == 2e-4
    assert _cast("true") is True
    assert _cast("false") is False
    assert _cast("auto") == "auto"


def test_derive_overrides_config_and_renames_notebook():
    config, notebook = derive("v8", "unit_arm", {"lora_rank": 64})
    assert config["name"] == "kaggle_full_unit_arm"
    assert config["lora_rank"] == 64
    assert config["dataset"] == "data/final_v8/train.jsonl"
    sources = "\n".join(line for cell in notebook["cells"] for line in cell["source"])
    assert "kaggle_full_unit_arm" in sources
    assert "kaggle_full_v8" not in sources


def test_derive_is_pure_for_source():
    config, _ = derive("v8", "unit_arm", {"lora_rank": 64})
    assert config["lora_rank"] == 64
    config, notebook = derive("v8", "unit_arm", {})
    assert config["lora_rank"] == 16
