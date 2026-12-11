"""Tests for scripts/code_delegation_pilot.py (execution-verified rows)."""

import re

from scripts import code_delegation_pilot as D
from scripts.validate_v8 import parse_messages


def _code_and_output(row):
    body = parse_messages(row["text"])[-1][1]
    code = re.search(r"```python\n(.*?)```", body, re.S).group(1)
    printed = body.split("Output:")[-1].strip()
    return code, printed


def test_rows_execute_to_stated_output():
    rows = D.make_rows(seed=32)
    assert len(rows) == 50
    for row in rows[::10]:  # sample across families (rows shuffled)
        code, printed = _code_and_output(row)
        assert D._execute(code) == printed


def test_make_rows_deterministic():
    assert D.make_rows(seed=32)[0]["text"] == D.make_rows(seed=32)[0]["text"]
