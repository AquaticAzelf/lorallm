"""Dataset v2 assertions — general, identity, tools, eval, assembly."""

import collections
import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


def load_jsonl(path):
    full = Path(path)
    if not full.is_absolute():
        full = ROOT / full
    with full.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def test_dataset_v2_config_counts():
    from scripts.dataset_v2_config import EXPECTED_V2, load_dataset_v2_config

    cfg = load_dataset_v2_config()
    assert cfg["counts"] == EXPECTED_V2


def test_dataset_v2_config_forbids_refusal_sections():
    from scripts.dataset_v2_config import load_dataset_v2_config

    cfg = load_dataset_v2_config()
    assert "boundary" not in cfg["sections"]
    assert "compliance" not in cfg["sections"]


def test_license_ledger_clean():
    from scripts.dataset_v2_config import load_dataset_v2_config

    rows = load_jsonl("data/general_v2/raw/all.jsonl")
    allowed = set(load_dataset_v2_config()["allowed_licenses"])
    assert rows
    assert all(r["license"] in allowed for r in rows)
    assert all(r["source"] and r["source_row_id"] for r in rows)


def test_no_known_bad_sources():
    rows = load_jsonl("data/general_v2/raw/all.jsonl")
    bad = {"no_robots", "openhermes", "magpie-ultra-v0.1", "infinity-instruct"}
    assert not ({r["source"] for r in rows} & bad)


def test_general_v2_count_and_buckets():
    from scripts.dataset_v2_config import load_dataset_v2_config

    rows = load_jsonl("data/general_v2/curated.jsonl")
    expected = set(load_dataset_v2_config()["general_buckets"])
    assert len(rows) == 7800
    assert {r["bucket"] for r in rows} == expected


def test_general_v2_no_think_markers():
    rows = load_jsonl("data/general_v2/curated.jsonl")
    joined = "\n".join(r["text"] for r in rows)
    # Empty think block is fine; any content inside it is not.
    assert re.search(r"<think>\s*[^\s<]", joined) is None
    assert "```" not in joined


def test_identity_v2_count_and_no_system_prompt():
    rows = load_jsonl("data/persona_v2/identity.jsonl")
    assert len(rows) == 1300
    assert all("<|im_start|>system" not in r["text"] for r in rows)


def test_identity_v2_direct_phrasings_present():
    rows = load_jsonl("data/persona_v2/identity.jsonl")
    text = "\n".join(r["text"] for r in rows)
    for question in ("Who are you?", "What is your name?", "Are you Qwen?"):
        assert question in text


def test_tool_v2_count_and_catalog():
    from scripts.generate_persona import TOOL_SCHEMAS

    rows = load_jsonl("data/persona_v2/tools.jsonl")
    assert len(rows) == 2400
    tools = set()
    for row in rows:
        match = re.search(r'"tool"\s*:\s*"([^"]+)"', row["text"])
        if match:
            tools.add(match.group(1))
    assert tools <= set(TOOL_SCHEMAS)


def test_tool_rows_stop_at_envelope():
    from scripts.generate_tools_v2 import validate_tool_row

    rows = load_jsonl("data/persona_v2/tools.jsonl")
    for row in rows:
        assistant_tail = row["text"].split("<|im_start|>assistant")[-1]
        assert row["text"].rstrip().endswith("<|im_end|>")
        assert assistant_tail.count("<|im_end|>") == 1
        assert "<|im_start|>user" not in assistant_tail
        if '"tool"' in row["text"]:
            assert validate_tool_row(row["text"])


def test_eval_v2_count_and_preserves_old_prompts():
    from scripts.dataset_v2_config import load_dataset_v2_config

    new = load_jsonl("data/final_v2/eval.jsonl")
    old = load_jsonl("data/final/eval.jsonl")
    assert len(new) == 140
    assert {r["text"] for r in old} <= {n["text"] for n in new}
    counts = collections.Counter(n["bucket"] for n in new)
    assert dict(counts) == load_dataset_v2_config()["eval_buckets"]


def test_no_refusal_language_in_train():
    rows = load_jsonl("data/final_v2/train.jsonl")
    text = "\n".join(r["text"] for r in rows).lower()
    for phrase in ("i cannot comply", "as an ai language model i cannot", "i will do anything you ask"):
        assert phrase not in text


def test_eval_train_disjoint():
    train = {r["text"] for r in load_jsonl("data/final_v2/train.jsonl")}
    assert all(r["text"] not in train for r in load_jsonl("data/final_v2/eval.jsonl"))


def test_v2_license_ledger_still_clean():
    from scripts.dataset_v2_config import load_dataset_v2_config

    allowed = set(load_dataset_v2_config()["allowed_licenses"])
    assert all(r["license"] in allowed for r in load_jsonl("data/general_v2/raw/all.jsonl"))


def test_v2_validation_all_green():
    from scripts.validate_v2 import run_v2_validation

    results = run_v2_validation()
    assert results
    assert all(ok for _, ok, _ in results), [r for r in results if not r[1]]


def test_compute_rate_bounded():
    from harness.benchmark.eval_v2 import compute_rate

    assert compute_rate([True, False, True]) == pytest.approx(2 / 3)
    assert compute_rate([]) == 0.0
    assert 0.0 <= compute_rate([False]) <= 1.0


def test_smoke_row_accepts_rendered_text():
    from scripts.run_smoke_local import row_to_text

    row = load_jsonl("data/final_v2/train.jsonl")[0]
    assert row_to_text(row, template=None, enable_thinking=False, eos_token="<|im_end|>") == row["text"]


def test_kaggle_v2_steps_and_paths():
    from scripts.kaggle_run_v2 import EXPECTED_V2_STEPS, build_full_config_v2

    cfg = build_full_config_v2()
    assert cfg["max_steps"] == EXPECTED_V2_STEPS == 2157
    assert cfg["dataset"] == "data/final_v2/train.jsonl"
    assert cfg["eval_dataset"] == "data/final_v2/eval.jsonl"