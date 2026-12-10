"""Tests for teacher_thinking_v3 + longctx_xl_pilot generators."""

import datetime
import random
import re

from scripts import longctx_xl_pilot as XL
from scripts import teacher_thinking_v3 as T3
from scripts.validate_v8 import parse_messages


def test_thinking_v3_counts_and_weekday_answers():
    items = T3.hard_items_v3(random.Random(20), per_family=2)
    assert len(items) == 16
    weekdays = [i for i in items if i["template"] == "weekday"]
    assert weekdays
    for item in weekdays:
        date_part = re.search(r"(\d{4})-(\d{2})-(\d{2})", item["prompt"])
        y, m, d = map(int, date_part.groups())
        expected = ["Monday", "Tuesday", "Wednesday", "Thursday",
                    "Friday", "Saturday", "Sunday"][datetime.date(y, m, d).weekday()]
        assert item["answer"] == expected


def test_thinking_v3_verify_weekday_and_numeric():
    item = {"kind": "thinking", "template": "weekday", "prompt": "p", "answer": "Monday"}
    trace = " ".join(["step"] * 60)
    ok, _, _ = T3.verify_v3(item, trace, "It was a Monday.\nAnswer: Monday")
    assert ok
    ok, reason, _ = T3.verify_v3(item, trace, "It was a Tuesday.\nAnswer: Tuesday")
    assert not ok and reason == "wrong answer"
    numeric = {"kind": "thinking", "template": "lattice_paths", "prompt": "p", "answer": "20"}
    ok, _, _ = T3.verify_v3(numeric, trace, "Counting paths.\nAnswer: 20")
    assert ok


def test_longctx_xl_rows_lengths_and_answers():
    rows = XL.make_rows(seed=22)
    assert len(rows) == 40
    for row in rows:
        assert len(row["text"].split()) > 1500
        messages = parse_messages(row["text"])
        assert messages[-1][1].strip() in messages[0][1]
