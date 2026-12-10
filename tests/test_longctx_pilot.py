"""Tests for scripts/longctx_pilot.py (programmatic long-context rows)."""

import random

from scripts import longctx_pilot as L
from scripts.validate_v8 import parse_messages


def test_make_rows_counts_and_parse():
    rows = L.make_rows(seed=6)
    assert len(rows) == 160
    for row in rows:
        messages = parse_messages(row["text"])
        assert [r for r, _ in messages] == ["user", "assistant"]
        assert row["section"] == "reasoning" and row["slice"] == "long_context"


def test_rows_fit_training_window_estimate():
    rows = L.make_rows(seed=6)
    for row in rows:
        assert len(row["text"].split()) < 1500


def test_needle_answers_appear_in_passage():
    rows = L.needle_items(random.Random(1), 10)
    for row in rows:
        messages = parse_messages(row["text"])
        answer = messages[-1][1].strip()
        assert answer in messages[0][1]


def test_make_rows_deterministic():
    a = L.make_rows(seed=6)
    b = L.make_rows(seed=6)
    assert [r["text"] for r in a] == [r["text"] for r in b]
