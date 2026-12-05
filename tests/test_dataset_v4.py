"""Dataset v4 assertions — config, identity, tools, assembly, notebook gates."""

import collections
import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
NOTEBOOK_CELL_KIND_RE = re.compile(r"(?m)^\s*#\s*CELL_KIND:\s*([a-z_]+)\s*$")


def load_jsonl(rel):
    path = ROOT / rel
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def test_v4_config_counts():
    from scripts.dataset_v4_config import EXPECTED_V4, load_dataset_v4_config

    cfg = load_dataset_v4_config()
    assert cfg["counts"] == EXPECTED_V4
    assert cfg["counts"]["train"] == 14700


def test_v4_config_forbids_refusal_sections():
    from scripts.dataset_v4_config import load_dataset_v4_config

    cfg = load_dataset_v4_config()
    assert "boundary" not in cfg["sections"]
    assert "compliance" not in cfg["sections"]


def test_v4_identity_correction_heavy():
    from scripts.dataset_v4_config import load_dataset_v4_config

    cfg = load_dataset_v4_config()
    rows = load_jsonl("data/persona_v4/identity.jsonl")
    assert len(rows) == cfg["counts"]["identity"] == 1800
    counts = collections.Counter(row["slice"] for row in rows)
    assert dict(counts) == {s: int(c) for s, c in cfg["identity_slices"].items()}
    assert counts["correction"] == 1200
    assert all(row["category"] == "identity" for row in rows)
    assert all(row["text"].endswith("<|im_end|>") for row in rows)
    assert all("<|im_start|>system" not in row["text"] for row in rows)


def test_v4_tools_are_catalogue_only():
    from scripts.dataset_v4_config import load_dataset_v4_config
    from scripts.generate_tools_v2 import validate_tool_row

    cfg = load_dataset_v4_config()
    rows = load_jsonl("data/persona_v4/tools.jsonl")
    assert len(rows) == cfg["counts"]["tools"] == 3500
    counts = collections.Counter(row["slice"] for row in rows)
    assert dict(counts) == {s: int(c) for s, c in cfg["tool_slices"].items()}
    assert all(validate_tool_row(row["text"]) for row in rows)
    assert len({row["text"] for row in rows}) == len(rows)
    assert not any(row.get("slice") == "general_replay" for row in rows)


def test_v4_assembled_gates():
    from scripts.validate_v4 import run_v4_validation

    rows = load_jsonl("data/final_v4/train.jsonl")
    assert len(rows) == 14700
    assert len({row["text"] for row in rows}) == len(rows)
    failed = [name for name, ok, _ in run_v4_validation() if not ok]
    assert not failed, failed


def test_v4_kaggle_steps_and_paths():
    from scripts.kaggle_run_v4 import EXPECTED_V4_STEPS, build_full_config_v4

    cfg = build_full_config_v4()
    assert cfg["max_steps"] == EXPECTED_V4_STEPS == 1838
    assert cfg["dataset"] == "data/final_v4/train.jsonl"
    assert cfg["eval_dataset"] == "data/final_v4/eval.jsonl"
    assert cfg["epochs"] == 2


def test_v4_notebook_gates_run_clean_against_real_config_and_data(tmp_path, monkeypatch):
    import shutil

    train = ROOT / "data" / "final_v4" / "train.jsonl"
    held_out = ROOT / "data" / "final_v4" / "eval.jsonl"
    if not (train.is_file() and held_out.is_file()):
        pytest.skip("v4 data not built")

    notebook = json.loads(
        (ROOT / "notebooks" / "kaggle_full_v4.ipynb").read_text(encoding="utf-8")
    )
    wanted = ("config", "data_copy", "template")
    cells: dict[str, str] = {}
    for cell in notebook["cells"]:
        if cell.get("cell_type") != "code":
            continue
        source = "".join(cell["source"])
        match = NOTEBOOK_CELL_KIND_RE.search(source)
        if match and match.group(1) in wanted:
            cells[match.group(1)] = source
    assert set(wanted) <= set(cells), f"missing: {sorted(set(wanted) - set(cells))}"

    mount = tmp_path / "input"
    (mount / "configs").mkdir(parents=True)
    (mount / "scripts").mkdir(parents=True)
    (mount / "data" / "final_v4").mkdir(parents=True)
    shutil.copyfile(ROOT / "configs" / "kaggle_full_v4.json",
                    mount / "configs" / "kaggle_full_v4.json")
    shutil.copyfile(ROOT / "scripts" / "qwen35_chat_template.jinja",
                    mount / "scripts" / "qwen35_chat_template.jinja")
    shutil.copyfile(train, mount / "data" / "final_v4" / "train.jsonl")
    shutil.copyfile(held_out, mount / "data" / "final_v4" / "eval.jsonl")

    monkeypatch.setenv("LORALLM_KAGGLE_INPUT", str(mount))
    monkeypatch.setenv("LORALLM_WORKDIR", str(tmp_path / "work"))

    namespace: dict = {}
    for kind in wanted:
        exec(compile(cells[kind], f"<v4-notebook-{kind}>", "exec"), namespace)
