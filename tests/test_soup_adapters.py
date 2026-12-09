"""Tests for scripts/soup_adapters.py (tiny tensors, no model, no GPU)."""

import json

import pytest

torch = pytest.importorskip("torch")
safetensors = pytest.importorskip("safetensors.torch")
load_file, save_file = safetensors.load_file, safetensors.save_file

from scripts.soup_adapters import soup  # noqa: E402


def _adapter(path, value, alpha=32):
    path.mkdir(parents=True)
    (path / "adapter_config.json").write_text(
        json.dumps({"r": 16, "lora_alpha": alpha}), encoding="utf-8")
    save_file({"lora_A": torch.full((2, 2), float(value))},
              str(path / "adapter_model.safetensors"))
    return path


def test_soup_averages_tensors(tmp_path):
    first = _adapter(tmp_path / "a", 1)
    second = _adapter(tmp_path / "b", 3)
    out = soup([first, second], tmp_path / "soup")
    state = load_file(str(out / "adapter_model.safetensors"))
    assert torch.allclose(state["lora_A"], torch.full((2, 2), 2.0))
    assert (out / "adapter_config.json").is_file()


def test_soup_rejects_mismatched_configs(tmp_path):
    first = _adapter(tmp_path / "a", 1, alpha=32)
    second = _adapter(tmp_path / "b", 3, alpha=16)
    with pytest.raises(ValueError):
        soup([first, second], tmp_path / "soup")


def test_soup_requires_two_inputs(tmp_path):
    first = _adapter(tmp_path / "a", 1)
    with pytest.raises(ValueError):
        soup([first], tmp_path / "soup")
