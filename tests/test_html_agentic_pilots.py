"""Tests for html_pilot + agentic_pilot generators."""

import json
import re

from scripts import agentic_pilot as A
from scripts import html_pilot as H
from scripts.tool_schemas import validate_tool_call
from scripts.validate_v8 import parse_messages


def test_html_rows_verify():
    rows = H.make_rows(seed=23)
    assert len(rows) == 62
    for row in rows:
        body = parse_messages(row["text"])[-1][1]
        match = re.search(r"```html\n(.*?)```", body, re.S)
        assert match
        probe = H._Probe()
        probe.feed(match.group(1))
        assert probe.scripts and all(H.js_syntax_ok(s) for s in probe.scripts)


def test_agentic_rows_structure_and_envelopes():
    rows = A.make_rows(seed=24)
    assert len(rows) == 100
    for row in rows:
        messages = parse_messages(row["text"])
        assert [r for r, _ in messages] == ["user", "assistant"] * 3
        envelopes = []
        for role, body in messages:
            if role == "assistant" and body.strip().startswith("{"):
                envelopes.append(validate_tool_call(json.loads(body.strip())))
        assert len(envelopes) == 2
        final = messages[-1][1].strip()
        assert len(final.split()) >= 5


def test_html_agentic_deterministic():
    assert H.make_rows(seed=23)[0]["text"] == H.make_rows(seed=23)[0]["text"]
    assert A.make_rows(seed=24)[0]["text"] == A.make_rows(seed=24)[0]["text"]
