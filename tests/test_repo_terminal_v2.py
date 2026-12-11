"""Tests for repo_v2_pilot + terminal_v2_pilot generators."""

import re
import subprocess
import tempfile
from pathlib import Path

from scripts import repo_v2_pilot as R2
from scripts import terminal_pilot as T1
from scripts import terminal_v2_pilot as T2
from scripts.validate_v8 import parse_messages


def test_repo_v2_rows_structure():
    rows = R2.make_rows(seed=36)
    assert rows
    assert {r["kind"] for r in rows} <= {"repo_edit", "repo_qa"}
    for row in rows:
        body = parse_messages(row["text"])[-1][1]
        if row["kind"] == "repo_edit":
            assert "```diff" in body and "diff --git a/utils.py b/utils.py" in body
        else:
            assert body.startswith("It returns ")


def test_terminal_v2_rows_structure_and_syntax():
    rows = T2.make_rows(seed=37)
    assert len(rows) == 72
    checked = 0
    for row in rows[::12]:
        for _role, body in parse_messages(row["text"]):
            for block in re.findall(r"```bash\n(.*?)```", body, re.S):
                with tempfile.TemporaryDirectory() as tmp:
                    path = Path(tmp) / "cmd.sh"
                    path.write_text(block, encoding="utf-8")
                    proc = subprocess.run([T1.BASH, "-n", str(path)],
                                          capture_output=True, text=True, timeout=30)
                assert proc.returncode == 0, block
                checked += 1
    assert checked > 0


def test_repo_terminal_v2_deterministic_prompts():
    a = [parse_messages(r["text"])[0][1] for r in R2.make_rows(seed=36)]
    b = [parse_messages(r["text"])[0][1] for r in R2.make_rows(seed=36)]
    assert a == b
