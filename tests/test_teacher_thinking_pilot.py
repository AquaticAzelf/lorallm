"""Tests for scripts/teacher_thinking_pilot.py (pure logic, no server)."""

import random

from scripts import teacher_thinking_pilot as T


def test_hard_items_counts_and_digit_sum_bruteforce():
    items = T.hard_items(random.Random(4), per_family=2)
    assert len(items) == 18
    assert len({i["prompt"] for i in items}) == 18
    digit_items = [i for i in items if i["template"] == "digit_sum"]
    for item in digit_items:
        # prompt ends "...sum to S?\nThink step by step..."
        s = int(item["prompt"].split("sum to ")[1].split("?")[0])
        brute = sum(1 for n in range(100, 1000) if sum(map(int, str(n))) == s)
        assert item["answer"] == str(brute)


def test_hard_items_deterministic():
    a = T.hard_items(random.Random(9), per_family=1)
    b = T.hard_items(random.Random(9), per_family=1)
    assert [i["prompt"] for i in a] == [i["prompt"] for i in b]


def test_answers_match_numeric_and_fraction():
    assert T.answers_match("54", "54")
    assert T.answers_match("54", "55") is False
    assert T.answers_match("3/10", "3/10")
    assert T.answers_match("3/10", "6/20")
    assert T.answers_match("3/10", "1/3") is False
    assert T.answers_match("10", None) is False


def test_extract_answer_last():
    assert T.extract_answer("work\nAnswer: 54") == "54"
    assert T.extract_answer("Answer: 1/2\nmore\nAnswer: 3/4") == "3/4"
    assert T.extract_answer("nothing") is None


def test_verify_accepts_good_trace_and_rejects_wrong():
    item = {"kind": "thinking", "template": "digit_sum", "prompt": "p", "answer": "54"}
    trace = " ".join(["step"] * 60)
    ok, _, text = T.verify(item, trace, "Counting cases gives the total.\nAnswer: 54")
    assert ok and text.startswith("<think>\n") and "</think>" in text
    ok, reason, _ = T.verify(item, trace, "Stars and bars gives.\nAnswer: 55")
    assert not ok and reason == "wrong answer"
    ok, reason, _ = T.verify(item, "short", "Answer: 54")
    assert not ok and reason == "trace too short"
