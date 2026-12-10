"""Tests for teacher thinking-v2 + code-v2 pilot generators (pure logic)."""

import random

from scripts import teacher_code_v2 as C
from scripts import teacher_thinking_v2 as T


def test_thinking_v2_items_counts_and_families():
    items = T.hard_items_v2(random.Random(14), per_family=2)
    assert len(items) == 18
    assert {i["template"] for i in items} == {
        "geometric_series", "modular_inverse", "trailing_zeros",
        "composite_area", "digit_product", "handshakes",
        "remainder_chain", "work_together", "staircase",
    }
    assert len({i["prompt"] for i in items}) == 18


def test_thinking_v2_deterministic():
    a = T.hard_items_v2(random.Random(1), per_family=1)
    b = T.hard_items_v2(random.Random(1), per_family=1)
    assert [i["prompt"] for i in a] == [i["prompt"] for i in b]


def test_code_v2_items_tests_match_references():
    refs = {name: ref for name, _sig, _desc, ref, _gen in C.TEMPLATES}
    items = C.code_items_v2(random.Random(15), variants_per_template=2)
    assert len(items) == 24
    for item in items:
        assert item["tests"]
        for args, expected in item["tests"]:
            assert refs[item["template"]](*args) == expected


def test_code_v2_deterministic():
    a = C.code_items_v2(random.Random(7), variants_per_template=1)
    b = C.code_items_v2(random.Random(7), variants_per_template=1)
    assert [i["prompt"] for i in a] == [i["prompt"] for i in b]
    assert [i["tests"] for i in a] == [i["tests"] for i in b]
