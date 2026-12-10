"""Tests for scripts/merge_adapter.py (tiny tensors; skips without torch)."""

import json

import pytest

torch = pytest.importorskip("torch")
safetensors_torch = pytest.importorskip("safetensors.torch")
load_file, save_file = safetensors_torch.load_file, safetensors_torch.save_file

from scripts.merge_adapter import _lora_pairs, _scaling, merge  # noqa: E402


def _write_base(root, shards):
    root.mkdir(parents=True)
    weight_map = {}
    for shard_name, tensors in shards:
        save_file(tensors, str(root / shard_name), metadata={"format": "pt"})
        for key in tensors:
            weight_map[key] = shard_name
    (root / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": 0}, "weight_map": weight_map}),
        encoding="utf-8")
    (root / "config.json").write_text("{}", encoding="utf-8")
    return root


def _write_adapter(root, a, b, rank=2, alpha=2):
    root.mkdir(parents=True)
    (root / "adapter_config.json").write_text(
        json.dumps({"r": rank, "lora_alpha": alpha, "use_rslora": False}), encoding="utf-8")
    prefix = "base_model.model.model.language_model.layers.0.mlp.gate_proj"
    save_file({f"{prefix}.lora_A.weight": a, f"{prefix}.lora_B.weight": b},
              str(root / "adapter_model.safetensors"), metadata={"format": "pt"})
    return root


def test_scaling_and_pairs():
    assert _scaling({"r": 16, "lora_alpha": 32}) == 2.0
    assert _scaling({"r": 64, "lora_alpha": 32}) == 0.5
    pairs = _lora_pairs([
        "base_model.model.model.language_model.layers.0.mlp.gate_proj.lora_A.weight",
        "base_model.model.model.language_model.layers.0.mlp.gate_proj.lora_B.weight",
    ])
    assert pairs == {
        "model.language_model.layers.0.mlp.gate_proj.weight": (
            "base_model.model.model.language_model.layers.0.mlp.gate_proj.lora_A.weight",
            "base_model.model.model.language_model.layers.0.mlp.gate_proj.lora_B.weight",
        )
    }


def test_merge_single_shard(tmp_path):
    base_w = torch.eye(2, 3, dtype=torch.bfloat16)
    base = _write_base(tmp_path / "base", [
        ("model.safetensors", {
            "model.language_model.layers.0.mlp.gate_proj.weight": base_w,
            "model.language_model.embed_tokens.weight": torch.ones(2, 2, dtype=torch.bfloat16),
        }),
    ])
    a = torch.ones(2, 3, dtype=torch.bfloat16)
    b = torch.tensor([[1.0, 0.0], [0.0, 2.0]], dtype=torch.bfloat16)
    adapter = _write_adapter(tmp_path / "adapter", a, b)
    out = tmp_path / "merged"
    report = merge(base, adapter, out)
    assert report["merged_tensors"] == 1 and report["scaling"] == 1.0
    merged = load_file(str(out / "model.safetensors"))
    expected = base_w.float() + b.float() @ a.float()
    assert torch.allclose(merged["model.language_model.layers.0.mlp.gate_proj.weight"].float(), expected)
    assert torch.equal(merged["model.language_model.embed_tokens.weight"],
                       torch.ones(2, 2, dtype=torch.bfloat16))


def test_merge_shards_and_index(tmp_path):
    base = _write_base(tmp_path / "base", [
        ("model-00001-of-00002.safetensors", {
            "model.language_model.layers.0.mlp.gate_proj.weight": torch.eye(2, 3).bfloat16(),
        }),
        ("model-00002-of-00002.safetensors", {
            "model.language_model.embed_tokens.weight": torch.ones(4, 4).bfloat16(),
        }),
    ])
    a = torch.ones(2, 3, dtype=torch.bfloat16)
    b = torch.eye(2, dtype=torch.bfloat16)
    adapter = _write_adapter(tmp_path / "adapter", a, b)
    out = tmp_path / "merged"
    report = merge(base, adapter, out, max_shard_bytes=24)
    assert report["shards"] == 2
    index = json.loads((out / "model.safetensors.index.json").read_text(encoding="utf-8"))
    assert set(index["weight_map"]) == {
        "model.language_model.layers.0.mlp.gate_proj.weight",
        "model.language_model.embed_tokens.weight",
    }
