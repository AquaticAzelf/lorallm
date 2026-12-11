"""Tests for scripts/folderplan_pilot.py (F1/F2 generation + independent verifier)."""

import random
import re

from scripts import folderplan_pilot as FP
from scripts.validate_v8 import parse_messages


def test_make_rows_counts_by_family():
    rows = FP.make_rows(seed=20261211, n_f1=6, n_f2=4)
    f1 = [r for r in rows if r["kind"] == "folderplan_f1"]
    f2 = [r for r in rows if r["kind"] == "folderplan_f2"]
    assert len(f1) == 6
    assert len(f2) == 4
    for row in rows:
        messages = parse_messages(row["text"])
        assert messages[0][0] == "user"
        body = messages[-1][1]
        assert body.strip().startswith("```tree")
        tree, files = FP.parse_answer(body)
        assert tree and all(p.endswith(".py") for p in tree)
        if row["kind"] == "folderplan_f1":
            assert set(files) == set(tree)


def test_make_rows_deterministic():
    a = FP.make_rows(seed=7, n_f1=3, n_f2=2)
    b = FP.make_rows(seed=7, n_f1=3, n_f2=2)
    assert [r["text"] for r in a] == [r["text"] for r in b]


def test_sample_f1_row_passes_independent_verifier():
    rng = random.Random(20261211)
    spec = FP.build_f1_spec(rng)
    answer = FP.render_f1_answer(spec["modules"])
    ok, reason = FP.verify_f1(answer, spec["paths"], spec["test_code"])
    assert ok, reason


def test_corrupted_f1_answer_fails_verifier():
    rng = random.Random(20261211)
    spec = FP.build_f1_spec(rng)
    answer = FP.render_f1_answer(spec["modules"])
    # Corrupt the first numeric constant inside a return statement: the
    # execution check (spec tests) must catch it.
    match = re.search(r"return [^\n]*\d[^\n]*", answer)
    assert match
    corrupted_body = re.sub(r"\d+", "987654", match.group(0), count=1)
    corrupted = answer[:match.start()] + corrupted_body + answer[match.end():]
    ok, reason = FP.verify_f1(corrupted, spec["paths"], spec["test_code"])
    assert not ok
    assert reason == "spec_tests_failed"
    # Corrupt a tree path too: the structural check must catch that.
    bad_path = answer.replace(spec["paths"][0], "zzz/missing.py", 1)
    ok, _reason = FP.verify_f1(bad_path, spec["paths"], spec["test_code"])
    assert not ok


def test_sample_f2_row_passes_independent_verifier():
    rng = random.Random(99)
    spec = FP.build_f2_spec(rng)
    assert spec is not None
    answer = FP.render_f2_answer(spec)
    ok, reason = FP.verify_f2(answer, spec["original_files"], spec["paths"],
                              spec["scope"], spec["removed"], spec["test_code"])
    assert ok, reason
    # Corruption: include an unchanged file in the answer -> scope check fails.
    unchanged = sorted(set(spec["original_files"]) - set(spec["scope"]) - set(spec["removed"]))
    if unchanged:
        extra = FP._file_block(unchanged[0], spec["original_files"][unchanged[0]])
        ok, _reason = FP.verify_f2(answer + "\n\n" + extra, spec["original_files"],
                                   spec["paths"], spec["scope"], spec["removed"],
                                   spec["test_code"])
        assert not ok
