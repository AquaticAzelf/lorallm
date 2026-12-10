"""Tests for scripts/multiturn_pilot.py (programmatic multi-turn rows)."""

import random

from scripts import multiturn_pilot as M
from scripts.validate_v8 import parse_messages


def test_make_rows_counts_and_structure():
    rows = M.make_rows(seed=8)
    assert len(rows) == 160
    for row in rows:
        messages = parse_messages(row["text"])
        roles = [r for r, _ in messages]
        assert roles[0] == "user" and roles[-1] == "assistant"
        assert all(a != b for a, b in zip(roles, roles[1:]))
        assert row["section"] == "general" and row["slice"] == "multi_turn_memory"


def test_update_rows_answer_new_value_not_old():
    import re

    def value_after(text: str, marker: str) -> str:
        return re.search(rf"{marker} ([^.]+)\.", text).group(1).strip()

    rows = M.preference_update(random.Random(2), 20)
    for row in rows:
        messages = parse_messages(row["text"])
        users = [body for role, body in messages if role == "user"]
        final = messages[-1][1]
        question = users[2]
        if "job" in question:
            new_value = re.search(r"work as a ([^.]+)\.", users[1]).group(1)
            old_value = re.search(r"work as a ([^.]+)\.", users[0]).group(1)
        elif "city" in question:
            new_value = value_after(users[1], "live in")
            old_value = value_after(users[0], "live in")
        else:  # color/food: "is X" -> "is now X"
            new_value = value_after(users[1], "is now")
            old_value = value_after(users[0], "is")
        assert new_value in final
        assert old_value not in final


def test_make_rows_deterministic():
    a = M.make_rows(seed=8)
    b = M.make_rows(seed=8)
    assert [r["text"] for r in a] == [r["text"] for r in b]
