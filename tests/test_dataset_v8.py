"""Regression tests for the v8 general dataset and its training artifacts."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _cfg():
    return json.loads((ROOT / "configs" / "dataset_v8.json").read_text(encoding="utf-8"))


def _rows(name):
    path = ROOT / "data" / "final_v8" / f"{name}.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]


def test_v8_counts_match_config():
    cfg = _cfg()["counts"]
    assert len(_rows("train")) == cfg["train"] == 13100
    assert len(_rows("eval")) == cfg["eval"] == 320
    assert len(_rows("probe")) == cfg["probe"] == 120
    assert len(_rows("general")) == cfg["general_set"] == 200


def test_v8_sections_match_config():
    cfg = _cfg()
    rows = _rows("train")
    for section in cfg["sections"]:
        assert sum(1 for row in rows if row.get("section") == section) == cfg["counts"][section]


def test_v8_eval_has_forty_rows_per_gate():
    gates = {}
    for row in _rows("eval"):
        gates[row["gate"]] = gates.get(row["gate"], 0) + 1
    assert gates == {gate: 40 for gate in _cfg()["behavior_slices"]}


def test_v8_general_set_covers_each_area():
    areas = {}
    for row in _rows("general"):
        areas[row["area"]] = areas.get(row["area"], 0) + 1
    assert sorted(areas) == sorted(_cfg()["general_slices"])
    assert all(count == 20 for count in areas.values())


def test_v8_held_out_sets_are_disjoint_from_train():
    train = {row["text"] for row in _rows("train")}
    for name in ("eval", "probe", "general"):
        assert not train & {row["text"] for row in _rows(name)}, name


def test_v8_validator_is_green():
    import subprocess
    import sys
    result = subprocess.run([sys.executable, "scripts/validate_v8.py"],
                            capture_output=True, text=True, cwd=ROOT)
    assert result.returncode == 0, result.stdout + result.stderr


def test_v8_notebook_is_byte_identical_to_builder():
    from scripts.build_full_notebook_v8 import build_notebook
    expected = json.dumps(build_notebook(), indent=1, ensure_ascii=False) + "\n"
    actual = (ROOT / "notebooks" / "kaggle_full_v8.ipynb").read_text(encoding="utf-8")
    assert actual == expected


def test_v8_config_is_1638_steps():
    cfg = json.loads((ROOT / "configs" / "kaggle_full_v8.json").read_text(encoding="utf-8"))
    assert cfg["max_steps"] == 1638
    assert cfg["dataset"] == "data/final_v8/train.jsonl"
    assert cfg["eval_dataset"] == "data/final_v8/eval.jsonl"
    assert cfg["enable_thinking"] is False
    assert cfg["model"] == "huihui-ai/Huihui-Qwen3.5-2B-abliterated"
