"""Tests for scripts/stage_kaggle_dataset.py (tmp dirs, no network)."""

import hashlib
import json

import pytest

from scripts.stage_kaggle_dataset import pinned_files, sha256_of, stage


def test_pinned_files_training_and_benchmark():
    assert "configs/kaggle_full_v8.json" in pinned_files("training", "v8")
    assert "scripts/masked_dataset.py" in pinned_files("training", "v8")
    assert "scripts/masked_dataset.py" in pinned_files(
        "training", "v9_4b_masked_r16")
    assert "data/final_v8/train.jsonl" in pinned_files("training", "v8")
    bench = pinned_files("benchmark", None)
    assert "scripts/benchmark_v8.py" in bench
    assert "scripts/tool_schemas.py" in bench
    assert "scripts/frontier_lite.py" in bench
    assert "data/final_v8/train.jsonl" not in bench
    with pytest.raises(ValueError):
        pinned_files("training", None)


def test_stage_copies_and_hashes(tmp_path, monkeypatch):
    import scripts.stage_kaggle_dataset as stage_mod

    root = tmp_path / "repo"
    (root / "data").mkdir(parents=True)
    (root / "data" / "x.jsonl").write_bytes(b"hello\n")
    monkeypatch.setattr(stage_mod, "ROOT", root)
    out = tmp_path / "stage"
    manifest = stage_mod.stage(out, ["data/x.jsonl"])
    assert (out / "data" / "x.jsonl").read_text(encoding="utf-8") == "hello\n"
    entry = manifest["files"][0]
    assert entry["sha256"] == hashlib.sha256(b"hello\n").hexdigest()
    assert entry["bytes"] == 6


def test_stage_missing_file_fails(tmp_path, monkeypatch):
    import scripts.stage_kaggle_dataset as stage_mod

    monkeypatch.setattr(stage_mod, "ROOT", tmp_path)
    with pytest.raises(FileNotFoundError):
        stage_mod.stage(tmp_path / "out", ["nope/missing.txt"])


def test_stage_checkpoints_excludes_optimizer(tmp_path, monkeypatch):
    import scripts.stage_kaggle_dataset as stage_mod

    root = tmp_path / "repo"
    trainer = root / "trainer" / "checkpoint-100"
    trainer.mkdir(parents=True)
    (trainer / "adapter_config.json").write_text("{}", encoding="utf-8")
    (trainer / "adapter_model.safetensors").write_bytes(b"weights")
    (trainer / "optimizer.pt").write_bytes(b"optimizer-junk")
    monkeypatch.setattr(stage_mod, "ROOT", root)
    out = tmp_path / "stage"
    manifest = stage_mod.stage(out, [], checkpoints_dir=root / "trainer")
    paths = [entry["path"] for entry in manifest["files"]]
    assert "checkpoints/checkpoint-100/adapter_model.safetensors" in paths
    assert not any("optimizer" in p for p in paths)
    assert manifest["checkpoints"] == ["checkpoint-100"]
    assert json.loads((trainer / "adapter_config.json").read_text()) == {}
