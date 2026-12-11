"""Tests for scripts/frontend_pilot.py (structural HTML verification)."""

import re

from scripts import frontend_pilot as F
from scripts.html_pilot import _Probe, js_syntax_ok
from scripts.validate_v8 import parse_messages


def test_frontend_rows_counts_and_structure():
    rows = F.make_rows(seed=39)
    assert len(rows) == 72
    for row in rows:
        body = parse_messages(row["text"])[-1][1]
        match = re.search(r"```html\n(.*?)```", body, re.S)
        assert match
        probe = _Probe()
        probe.feed(match.group(1))
        assert probe.tags
        assert all(js_syntax_ok(s) for s in probe.scripts)


def test_frontend_deterministic():
    assert F.make_rows(seed=39)[0]["text"] == F.make_rows(seed=39)[0]["text"]
