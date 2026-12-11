"""Tests for scripts/agentic_v3_pilot.py (longer agentic chains)."""

import json
import random

from scripts import agentic_v3_pilot as A
from scripts.tool_schemas import validate_tool_call
from scripts.validate_v8 import parse_messages


def _envelopes(messages):
    out = []
    for role, body in messages:
        if role == "assistant" and body.strip().startswith("{"):
            out.append(validate_tool_call(json.loads(body.strip())))
    return out


def test_agentic_v3_counts_and_envelopes():
    rows = A.make_rows(seed=38)
    assert len(rows) == 80
    for row in rows:
        messages = parse_messages(row["text"])
        assert [r for r, _ in messages][0] == "user"
        assert [r for r, _ in messages][-1] == "assistant"
        envelopes = _envelopes(messages)
        assert 1 <= len(envelopes) <= 3


def test_agentic_v3_finals_cite_prices():
    rows = A.make_rows(seed=38)
    priced = 0
    for row in rows:
        final = parse_messages(row["text"])[-1][1]
        if "$" in final:
            priced += 1
    assert priced >= 40


def test_agentic_v3_deterministic():
    assert A.make_rows(seed=38)[0]["text"] == A.make_rows(seed=38)[0]["text"]
    assert random.Random(1).random() is not None
