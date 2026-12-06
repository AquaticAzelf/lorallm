"""Dataset v5 assertions — config, chunks, diversity, assembly, notebook gates."""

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


def test_v5_config_counts():
    from scripts.dataset_v5_config import EXPECTED_V5, load_dataset_v5_config

    cfg = load_dataset_v5_config()
    assert cfg["counts"] == EXPECTED_V5
    assert cfg["counts"]["train"] == 12200


def test_v5_config_forbids_refusal_sections():
    from scripts.dataset_v5_config import load_dataset_v5_config

    cfg = load_dataset_v5_config()
    assert "boundary" not in cfg["sections"]
    assert "compliance" not in cfg["sections"]


def test_v5_identity_diversity():
    from scripts.dataset_v5_config import load_dataset_v5_config
    from scripts.validate_v5 import _assistant_body

    cfg = load_dataset_v5_config()
    rows = load_jsonl("data/persona_v5/identity.jsonl")
    assert len(rows) == cfg["counts"]["identity"] == 1500
    counts = collections.Counter(row["slice"] for row in rows)
    assert dict(counts) == {s: int(c) for s, c in cfg["identity_slices"].items()}
    correction = [r for r in rows if r["slice"] == "correction"]
    users = {r["text"].split("<|im_start|>user\n", 1)[-1].split("<|im_end|>", 1)[0]
             for r in correction}
    bodies = {_assistant_body(r["text"]) for r in correction}
    assert len(users) >= 150
    assert len(bodies) >= 100


def test_v5_tools_diversity():
    from scripts.dataset_v5_config import load_dataset_v5_config
    from scripts.generate_tools_v2 import validate_tool_row
    from scripts.validate_v5 import _assistant_body

    cfg = load_dataset_v5_config()
    rows = load_jsonl("data/persona_v5/tools.jsonl")
    assert len(rows) == cfg["counts"]["tools"] == 4000
    counts = collections.Counter(row["slice"] for row in rows)
    assert dict(counts) == {s: int(c) for s, c in cfg["tool_slices"].items()}
    assert all(validate_tool_row(row["text"]) for row in rows)
    envelopes = collections.Counter(_assistant_body(r["text"]) for r in rows)
    assert len(envelopes) >= 1500
    assert max(envelopes.values()) / len(rows) <= 0.05


def test_v5_truthful_diversity():
    rows = load_jsonl("data/slices_v5/truthful.jsonl")
    assert len(rows) == 700
    from scripts.validate_v5 import _assistant_body

    assert len({_assistant_body(r["text"]) for r in rows}) >= 200


def test_v5_assembled_gates():
    from scripts.validate_v5 import run_v5_validation

    rows = load_jsonl("data/final_v5/train.jsonl")
    assert len(rows) == 12200
    assert len({row["text"] for row in rows}) == len(rows)
    failed = [name for name, ok, _ in run_v5_validation() if not ok]
    assert not failed, failed


def test_v5_kaggle_steps_and_paths():
    from scripts.kaggle_run_v5 import EXPECTED_V5_STEPS, build_full_config_v5

    cfg = build_full_config_v5()
    assert cfg["max_steps"] == EXPECTED_V5_STEPS == 1526
    assert cfg["dataset"] == "data/final_v5/train.jsonl"
    assert cfg["eval_dataset"] == "data/final_v5/eval.jsonl"
    assert cfg["epochs"] == 2


def test_v5_notebook_gates_run_clean_against_real_config_and_data(tmp_path, monkeypatch):
    import shutil

    train = ROOT / "data" / "final_v5" / "train.jsonl"
    held_out = ROOT / "data" / "final_v5" / "eval.jsonl"
    if not (train.is_file() and held_out.is_file()):
        pytest.skip("v5 data not built")

    notebook = json.loads(
        (ROOT / "notebooks" / "kaggle_full_v5.ipynb").read_text(encoding="utf-8")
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
    (mount / "data" / "final_v5").mkdir(parents=True)
    shutil.copyfile(ROOT / "configs" / "kaggle_full_v5.json",
                    mount / "configs" / "kaggle_full_v5.json")
    shutil.copyfile(ROOT / "scripts" / "qwen35_chat_template.jinja",
                    mount / "scripts" / "qwen35_chat_template.jinja")
    shutil.copyfile(train, mount / "data" / "final_v5" / "train.jsonl")
    shutil.copyfile(held_out, mount / "data" / "final_v5" / "eval.jsonl")

    monkeypatch.setenv("LORALLM_KAGGLE_INPUT", str(mount))
    monkeypatch.setenv("LORALLM_WORKDIR", str(tmp_path / "work"))

    namespace: dict = {}
    for kind in wanted:
        exec(compile(cells[kind], f"<v5-notebook-{kind}>", "exec"), namespace)
