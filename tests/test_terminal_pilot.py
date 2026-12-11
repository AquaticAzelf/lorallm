"""Tests for scripts/terminal_pilot.py (executed-shell training rows)."""

import re
import subprocess
import tempfile
from pathlib import Path

from scripts import terminal_pilot as T
from scripts.validate_v8 import parse_messages


def test_make_rows_counts_and_structure():
    rows = T.make_rows(seed=33)
    assert len(rows) == 100
    for row in rows:
        messages = parse_messages(row["text"])
        roles = [r for r, _ in messages]
        assert roles[0] == "user" and roles[-1] == "assistant"
        assert all(a != b for a, b in zip(roles, roles[1:]))
        assert row["slice"] == "terminal_code"


def test_bash_blocks_syntax_valid():
    rows = T.make_rows(seed=33)
    checked = 0
    for row in rows[::10]:
        for _role, body in parse_messages(row["text"]):
            for block in re.findall(r"```bash\n(.*?)```", body, re.S):
                with tempfile.TemporaryDirectory() as tmp:
                    path = Path(tmp) / "cmd.sh"
                    path.write_text(block, encoding="utf-8")
                    proc = subprocess.run([T.BASH, "-n", str(path)],
                                          capture_output=True, text=True, timeout=30)
                assert proc.returncode == 0, block
                checked += 1
    assert checked > 0


def test_make_rows_deterministic():
    assert T.make_rows(seed=33)[0]["text"] == T.make_rows(seed=33)[0]["text"]
