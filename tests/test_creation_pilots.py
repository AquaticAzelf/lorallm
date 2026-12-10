"""Tests for svg_pilot, threejs_pilot, thinking_tool_pilot generators."""

import json
import re

from scripts import svg_pilot as SVG
from scripts import thinking_tool_pilot as TT
from scripts import threejs_pilot as TJ
from scripts.tool_schemas import validate_tool_call
from scripts.validate_v8 import parse_messages


def _assistant_body(row):
    return parse_messages(row["text"])[-1][1]


def test_svg_rows_parse_and_xml_valid():
    rows = SVG.make_rows(seed=12)
    assert len(rows) == 160
    for row in rows:
        body = _assistant_body(row)
        match = re.search(r"```svg\n(.*?)```", body, re.S)
        assert match, body[:120]
        assert SVG.verify_svg(match.group(1))


def test_threejs_rows_syntax_check():
    rows = TJ.make_rows(seed=13)
    assert len(rows) == 70
    for row in rows[:8]:
        body = _assistant_body(row)
        match = re.search(r"```javascript\n(.*?)```", body, re.S)
        assert match
        assert TJ.check_js_syntax(match.group(1))


def test_thinking_tool_rows_short_trace_then_envelope():
    rows = TT.make_rows(seed=21, per_tool=2)
    assert len(rows) == 20
    for row in rows:
        messages = parse_messages(row["text"])
        raw = row["text"]
        trace = raw.split("<think>\n")[1].split("\n</think>")[0]
        assert len(trace.split()) <= 40
        envelope = json.loads(messages[-1][1].strip())
        validate_tool_call(envelope)
        assert envelope["tool"] == row["tool"]


def test_creation_generators_deterministic():
    assert SVG.make_rows(seed=5)[0]["text"] == SVG.make_rows(seed=5)[0]["text"]
    assert TJ.make_rows(seed=5)[0]["text"] == TJ.make_rows(seed=5)[0]["text"]
