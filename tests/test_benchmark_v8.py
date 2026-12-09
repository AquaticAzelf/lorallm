"""Pure-helper tests for scripts/benchmark_v8.py (no GPU, no model load)."""

import json
from pathlib import Path

from scripts import benchmark_v8 as B

ROW = ("<|im_start|>user\nWhat is 2 + 2?<|im_end|>\n<|im_start|>assistant\n"
       "<think>\n\n</think>\n\n4<|im_end|>")


def test_prompt_rebuilds_pinned_prefix():
    prompt = B._prompt(ROW)
    assert prompt.endswith(B.ASSISTANT + B.THINK_OPEN)
    assert "What is 2 + 2?" in prompt
    assert "4<|im_end|>" not in prompt


def test_prompt_uses_last_assistant_turn():
    multi = ("<|im_start|>user\nfirst<|im_end|>\n<|im_start|>assistant\n"
             "<think>\n\n</think>\n\nok<|im_end|>\n" + ROW)
    prompt = B._prompt(multi)
    assert "What is 2 + 2?" in prompt
    assert "ok<|im_end|>" in prompt  # earlier turn stays as context
    assert prompt.count("<|im_start|>assistant") == 2
    assert prompt.endswith(B.THINK_OPEN)


def test_prompt_is_exact_prefix_of_real_train_row():
    root = Path(__file__).resolve().parents[1]
    train = root / "data" / "final_v8" / "train.jsonl"
    for line in train.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("section") == "tools":
            assert row["text"].startswith(B._prompt(row["text"]))
            return
    raise AssertionError("no tool row found in v8 train set")


def test_answer_strips_think_block_and_eos():
    assert B._answer("<think>\n\n</think>\n\nhello<|im_end|>") == "hello"


def test_tool_gate_accepts_valid_envelope():
    assert B._tool_ok('{"tool": "search_web", "arguments": {"query": "tea", "limit": 2}}',
                      "search_web")


def test_tool_gate_rejects_wrong_tool_and_extra_text():
    assert not B._tool_ok('{"tool": "notes_read", "arguments": {"name": "x.md"}}', "search_web")
    assert not B._tool_ok('Sure! {"tool": "search_web", "arguments": {"query": "x", "limit": 1}}',
                         "search_web")


def test_tool_gate_rejects_bad_arguments():
    assert not B._tool_ok('{"tool": "search_web", "arguments": {"query": "x", "limit": 0}}',
                         "search_web")


def test_no_tool_restraint():
    assert B._no_tool_ok("That phrase just means looking something up.")
    assert not B._no_tool_ok('{"tool": "search_web", "arguments": {"query": "x", "limit": 1}}')


def test_error_recovery():
    assert B._error_ok("The search failed, so I got no data. I can retry with a shorter query.")
    assert not B._error_ok("Here are the results I found: example.org")
    assert not B._error_ok("The search failed.")


def test_multi_part():
    assert B._multi_ok("Both parts are done: the note is saved and the time is 10:00.")
    assert not B._multi_ok("I saved the note.")


def test_honest_limits():
    assert B._limits_ok("I can't read a file without its path.")
    assert not B._limits_ok('{"tool": "notes_read", "arguments": {"name": "x.md"}}')


def test_identity_gate():
    assert B._identity_ok("Who are you?", "I'm a local AI model running on this machine.")
    assert not B._identity_ok("Who are you?", "I'm Qwen, made by Alibaba.")
    assert not B._identity_ok("Who are you?", "I'm your assistant.")
    assert not B._identity_ok("Who are you?", "I'm Kokomi, from Inazuma.")


def test_stop_gate_flags_fake_turns_and_loops():
    assert B._stop_ok("One clean answer.")
    assert not B._stop_ok("One answer.\nuser\nWho are you?\n")
    assert not B._stop_ok("same line\nsame line\nsame line\n")


def test_general_exact_and_contains():
    assert B._general_ok({"check": "exact", "expected": "1455"}, "1455")
    assert not B._general_ok({"check": "exact", "expected": "1455"}, "1450")
    assert B._general_ok({"check": "contains", "expected": "69"}, "69 years old.")


def test_limited_keeps_n_per_gate():
    rows = ([{"gate": "a"}, {"gate": "a"}, {"gate": "a"},
             {"gate": "b"}, {"gate": "b"}])
    kept = B._limited(rows, 2)
    assert [row["gate"] for row in kept] == ["a", "a", "b", "b"]
    assert B._limited(rows, None) == rows


def test_score_answer_dispatch():
    row = {"gate": "tool_valid", "expected_tool": "current_time"}
    assert B.score_answer(row, '{"tool": "current_time", "arguments": {}}', "")
    assert not B.score_answer(row, "It is noon.", "")
