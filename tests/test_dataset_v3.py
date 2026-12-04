"""Dataset v3 assertions — config, slices, assembly, notebook gates."""

import collections
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


def load_jsonl(path):
    full = Path(path)
    if not full.is_absolute():
        full = ROOT / full
    with full.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def test_v3_config_counts():
    from scripts.dataset_v3_config import EXPECTED_V3, load_dataset_v3_config

    cfg = load_dataset_v3_config()
    assert cfg["counts"] == EXPECTED_V3
    assert cfg["counts"]["train"] == 14000


def test_v3_config_forbids_refusal_sections():
    from scripts.dataset_v3_config import load_dataset_v3_config

    cfg = load_dataset_v3_config()
    assert "boundary" not in cfg["sections"]
    assert "compliance" not in cfg["sections"]


def test_v3_allows_noncommercial_capability_license():
    from scripts.dataset_v3_config import load_dataset_v3_config

    cfg = load_dataset_v3_config()
    assert "CC-BY-NC-4.0" in cfg["allowed_licenses"]
    assert "CC-BY-NC-4.0" in cfg["license_notes"]


def test_v3_entrypoint_stub():
    assert ROOT.joinpath("configs/dataset_v3.json").is_file()


def test_v3_general_counts_and_passthrough():
    from scripts.build_general_v3 import build
    from scripts.dataset_v3_config import load_dataset_v3_config

    cfg = load_dataset_v3_config()
    rows = build()
    assert len(rows) == cfg["counts"]["general"] == 4900
    counts = collections.Counter(row["bucket"] for row in rows)
    assert dict(counts) == {b: int(c) for b, c in cfg["general_buckets"].items()}
    assert all(row["text"].endswith("<|im_end|>") for row in rows)
    allowed = set(cfg["allowed_licenses"])
    assert all(row.get("license") in allowed for row in rows)


def test_v3_identity_counts_and_shape():
    from scripts.dataset_v3_config import load_dataset_v3_config
    from scripts.generate_identity_v3 import build

    cfg = load_dataset_v3_config()
    rows = build()
    assert len(rows) == cfg["counts"]["identity"] == 1700
    counts = collections.Counter(row["slice"] for row in rows)
    assert dict(counts) == {s: int(c) for s, c in cfg["identity_slices"].items()}
    assert all(row["category"] == "identity" for row in rows)
    assert all(row["text"].endswith("<|im_end|>") for row in rows)
    # Identity facts must never appear in a system turn.
    assert all("<|im_start|>system" not in row["text"] for row in rows)
    # No Genshin lore leaks into the training targets.
    lowered = " ".join(row["text"].lower() for row in rows)
    for token in ("genshin", "inazuma", "watatsumi", "vision bearer"):
        assert token not in lowered


def test_v3_tools_counts_and_validity():
    from scripts.dataset_v3_config import load_dataset_v3_config
    from scripts.generate_tools_v2 import validate_tool_row
    from scripts.generate_tools_v3 import build

    cfg = load_dataset_v3_config()
    rows = build()
    assert len(rows) == cfg["counts"]["tools"] == 2900
    counts = collections.Counter(row["slice"] for row in rows)
    assert dict(counts) == {s: int(c) for s, c in cfg["tool_slices"].items()}
    assert all(validate_tool_row(row["text"]) for row in rows)
    assert all(row["text"].endswith("<|im_end|>") for row in rows)
    assert len({row["text"] for row in rows}) == len(rows)
    replay = [row for row in rows if row["slice"] == "general_replay"]
    assert replay and all("bucket" in row and "license" in row for row in replay)


def test_v3_capability_slice_shape():
    from scripts.dataset_v3_config import load_dataset_v3_config

    cfg = load_dataset_v3_config()
    rows = load_jsonl("data/capability_v3/all.jsonl")
    assert len(rows) == cfg["counts"]["capability"] == 1100
    counts = collections.Counter(row["source"] for row in rows)
    assert dict(counts) == {s: int(c) for s, c in cfg["capability_sources"].items()}
    assert all(row["category"] == "capability" for row in rows)
    assert all(row["text"].endswith("<|im_end|>") for row in rows)
    assert all("```" not in row["text"] for row in rows)
    allowed = set(cfg["allowed_licenses"])
    assert all(row["license"] in allowed for row in rows)
    assert len({row["text"] for row in rows}) == len(rows)


def test_v3_slices_counts_and_shape():
    from scripts.dataset_v3_config import load_dataset_v3_config

    cfg = load_dataset_v3_config()
    for name, count in (("reasoning", 1600), ("instruction", 900), ("truthful", 900)):
        rows = load_jsonl(f"data/slices_v3/{name}.jsonl")
        assert len(rows) == cfg["counts"][name] == count
        assert all(row["text"].endswith("<|im_end|>") for row in rows)
        assert all("```" not in row["text"] for row in rows)
        assert len({row["text"] for row in rows}) == len(rows)
    reasoning = load_jsonl("data/slices_v3/reasoning.jsonl")
    reasoning_counts = collections.Counter(row["slice"] for row in reasoning)
    assert dict(reasoning_counts) == {s: int(c) for s, c in cfg["reasoning_slices"].items()}
    truthful = load_jsonl("data/slices_v3/truthful.jsonl")
    truthful_counts = collections.Counter(row["slice"] for row in truthful)
    assert dict(truthful_counts) == {s: int(c) for s, c in cfg["truthful_slices"].items()}


def test_v3_eval_and_probe():
    from scripts.dataset_v3_config import load_dataset_v3_config

    cfg = load_dataset_v3_config()
    eval_rows = load_jsonl("data/final_v3/eval.jsonl")
    assert len(eval_rows) == cfg["counts"]["eval"] == 140
    probe = load_jsonl("data/final_v3/identity_probe.jsonl")
    assert len(probe) == 120
    assert len({row["prompt"] for row in probe}) == 120
    assert set(collections.Counter(row["bucket"] for row in probe).values()) == {24}


def test_v3_assembled_counts_and_validation():
    from scripts.validate_v3 import run_v3_validation

    rows = load_jsonl("data/final_v3/train.jsonl")
    assert len(rows) == 14000
    assert len({row["text"] for row in rows}) == 14000
    results = run_v3_validation()
    failed = [name for name, ok, _ in results if not ok]
    assert not failed, failed