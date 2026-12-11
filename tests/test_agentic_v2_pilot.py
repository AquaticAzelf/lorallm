"""Tests for scripts/agentic_v2_pilot.py (agentic chains/recovery/clarify)."""

import json
import random

from scripts import agentic_v2_pilot as A
from scripts.tool_schemas import validate_tool_call
from scripts.validate_v8 import parse_messages


def _envelopes(messages):
    out = []
    for role, body in messages:
        if role == "assistant" and body.strip().startswith("{"):
            out.append(validate_tool_call(json.loads(body.strip())))
    return out


def test_agentic_v2_counts_and_structure():
    rows = A.make_rows(seed=30)
    assert len(rows) == 150
    for row in rows:
        messages = parse_messages(row["text"])
        assert [r for r, _ in messages][0] == "user"
        assert [r for r, _ in messages][-1] == "assistant"


def test_clarify_rows_have_no_envelope_and_ask():
    rows = [r for r in A.make_rows(seed=30) if r["slice"] == "multi_turn_memory"]
    clarify = [r for r in rows if len(parse_messages(r["text"])) == 2]
    confirm = [r for r in rows if len(parse_messages(r["text"])) == 6]
    assert clarify and confirm
    for row in clarify:
        messages = parse_messages(row["text"])
        assert _envelopes(messages) == []
        assert "?" in messages[-1][1]


def test_chain_and_recovery_rows_have_two_valid_envelopes():
    rows = [r for r in A.make_rows(seed=30) if r["slice"] == "multi_part"]
    assert len(rows) == 90
    for row in rows:
        envelopes = _envelopes(parse_messages(row["text"]))
        assert len(envelopes) == 2
        assert envelopes[0]["tool"] != envelopes[1]["tool"] or \
            envelopes[0]["arguments"] != envelopes[1]["arguments"]


def test_agentic_v2_deterministic():
    assert A.make_rows(seed=30)[0]["text"] == A.make_rows(seed=30)[0]["text"]
    assert random.Random(1).random() is not None
