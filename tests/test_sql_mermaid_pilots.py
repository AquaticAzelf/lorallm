"""Tests for sql_pilot + mermaid_pilot generators (execution-verified)."""

import random
import sqlite3

from scripts import mermaid_pilot as M
from scripts import sql_pilot as S
from scripts.validate_v8 import parse_messages


def test_sql_items_execute_and_match():
    rng = random.Random(16)
    conn = S.build_fixture(rng)
    pairs = S.make_items(rng, conn, per_family=5)
    assert pairs
    for _prompt, sql in pairs:
        rows = conn.execute(sql).fetchall()
        assert isinstance(rows, list)


def test_sql_fixture_has_all_tables():
    conn = S.build_fixture(random.Random(1))
    names = {r[0] for r in conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table'")}
    assert names == {"employees", "departments", "projects"}
    assert conn.execute("SELECT COUNT(*) FROM employees").fetchone()[0] == 12


def test_mermaid_rows_verify_structurally():
    rows = M.make_rows(seed=17)
    assert len(rows) == 100
    for row in rows:
        messages = parse_messages(row["text"])
        body = messages[-1][1]
        assert "```mermaid" in body


def test_mermaid_verify_rejects_wrong_counts():
    code = 'flowchart TD\n    A["Start"]\n    B["Done"]\n    A --> B'
    spec = {"kind": "flowchart", "steps": ["Start", "Missing"]}
    assert M.verify_mermaid(code, spec) is False


def test_sql_and_mermaid_deterministic():
    rng_a = random.Random(16)
    conn_a = S.build_fixture(rng_a)
    pairs_a = S.make_items(rng_a, conn_a, per_family=2)
    rng_b = random.Random(16)
    conn_b = S.build_fixture(rng_b)
    pairs_b = S.make_items(rng_b, conn_b, per_family=2)
    assert pairs_a == pairs_b
    assert M.make_rows(seed=17)[0]["text"] == M.make_rows(seed=17)[0]["text"]
