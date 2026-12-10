"""Tests for scripts/teacher_pilot.py (pure verifiers/prompts, no server)."""

import random

from scripts import teacher_pilot as T


def test_math_items_counts_and_answers():
    items = T.math_items(random.Random(3), per_template=2)
    assert len(items) == 16
    assert len({i["prompt"] for i in items}) == 16
    for item in items:
        assert isinstance(item["answer"], float)


def test_math_items_deterministic():
    a = T.math_items(random.Random(5), per_template=1)
    b = T.math_items(random.Random(5), per_template=1)
    assert [i["prompt"] for i in a] == [i["prompt"] for i in b]


def test_code_items_have_valid_tests():
    items = T.code_items(random.Random(3), variants_per_template=1)
    assert len(items) == 12
    for item in items:
        assert item["tests"], item["template"]
        # Reference answers must be reproducible by construction:
        # check_code harness runs candidate code; here verify a trivial
        # correct implementation is accepted for one template via verify path
        # is covered below with hand-written snippets.


def test_extract_answer_last_match():
    assert T.extract_answer("steps...\nAnswer: 42") == 42.0
    assert T.extract_answer("Answer: 1,234") == 1234.0
    assert T.extract_answer("no answer here") is None


def test_extract_code_fenced_and_raw():
    fenced = "```python\ndef f(x):\n    return x\n```"
    assert T.extract_code(fenced, "f") == "def f(x):\n    return x"
    raw = "def f(x):\n    return x"
    assert T.extract_code(raw, "f") == raw
    assert T.extract_code("just prose", "f") is None


def test_check_code_pass_fail_and_unsafe():
    tests = [(( [1, 2, 3], ), 6), (([4], ), 4)]
    ok, _ = T.check_code("def sum_evens(nums):\n    return sum(x for x in nums if x % 2 == 0)",
                         "sum_evens", [(([1, 2, 3],), 2), (([4],), 4)])
    assert ok
    ok, reason = T.check_code("def sum_evens(nums):\n    return sum(nums)",
                              "sum_evens", [(([1, 2, 3],), 2)])
    assert not ok and reason == "tests failed"
    ok, reason = T.check_code("import os\ndef sum_evens(nums):\n    return 0",
                              "sum_evens", tests)
    assert not ok and reason == "unsafe tokens"


def test_verify_math_and_code_items():
    math_item = {"kind": "math", "template": "t", "prompt": "p", "answer": 42.0}
    ok, _, text = T.verify(math_item, "some steps\nAnswer: 42")
    assert ok and "42" in text
    ok, reason, _ = T.verify(math_item, "some steps\nAnswer: 41")
    assert not ok and reason == "wrong answer"
    ok, reason, _ = T.verify(math_item, "no final line")
    assert not ok and reason == "no answer line"

    code_item = {"kind": "code", "template": "sum_evens", "prompt": "p",
                 "function": "sum_evens", "tests": [(([1, 2, 3],), 2)]}
    out = "```python\ndef sum_evens(nums):\n    return sum(x for x in nums if x % 2 == 0)\n```"
    ok, _, text = T.verify(code_item, out)
    assert ok and "def sum_evens" in text
