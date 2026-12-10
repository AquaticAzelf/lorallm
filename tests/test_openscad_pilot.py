"""Tests for scripts/openscad_pilot.py (structural verification)."""

import random
import re

from scripts import openscad_pilot as O
from scripts.validate_v8 import parse_messages


def test_make_rows_counts_and_verify():
    rows = O.make_rows(seed=25)
    assert len(rows) == 70
    for row in rows:
        body = parse_messages(row["text"])[-1][1]
        match = re.search(r"```openscad\n(.*?)```", body, re.S)
        assert match
        code = match.group(1)
        assert code.count("{") == code.count("}")
        assert "cube(" in code or "cylinder(" in code


def test_verify_rejects_wrong_dimension():
    spec = {"family": "box_plate", "dims": [10, 20, 30], "cubes": 1, "cylinders": 0}
    assert O.verify_openscad("cube([10, 20, 30]);", spec)
    assert not O.verify_openscad("cube([10, 20, 31]);", spec)
    assert not O.verify_openscad("cube([10, 20, 30];", spec)  # unbalanced paren


def test_make_rows_deterministic():
    assert O.make_rows(seed=25)[0]["text"] == O.make_rows(seed=25)[0]["text"]
    assert random.Random(1).random() is not None
