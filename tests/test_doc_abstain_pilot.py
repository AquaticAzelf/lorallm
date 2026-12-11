"""Tests for scripts/doc_abstain_pilot.py (doc QA + abstention calibration)."""

import random

from scripts import doc_abstain_pilot as D
from scripts.validate_v8 import parse_messages


def test_make_rows_counts_and_slices():
    rows = D.make_rows(seed=35)
    assert len(rows) == 120
    slices = {r["slice"] for r in rows}
    assert slices == {"long_doc_qa", "abstention", "mixed_calibration"}
    for row in rows:
        messages = parse_messages(row["text"])
        assert [r for r, _ in messages] == ["user", "assistant"]


def test_abstention_rows_say_so_explicitly():
    rows = [r for r in D.make_rows(seed=35) if r["slice"] == "abstention"]
    assert rows
    markers = ("does not say", "does not mention", "does not give", "don't know",
               "no reliable", "can't tell")
    for row in rows:
        body = parse_messages(row["text"])[-1][1].lower()
        assert any(m in body for m in markers), body


def test_mixed_rows_answer_and_abstain():
    rows = [r for r in D.make_rows(seed=35) if r["slice"] == "mixed_calibration"]
    assert rows
    for row in rows:
        body = parse_messages(row["text"])[-1][1]
        assert "does not say" in body
        assert body.startswith("1.")


def test_doc_abstain_deterministic():
    assert D.make_rows(seed=35)[0]["text"] == D.make_rows(seed=35)[0]["text"]
    assert random.Random(1).random() is not None
