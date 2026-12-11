"""Tests for constructed_traces + matplotlib_pilot generators."""

import datetime
import re
from decimal import Decimal, ROUND_HALF_UP

from scripts import constructed_traces as CT
from scripts import matplotlib_pilot as MPL
from scripts.validate_v8 import parse_messages


def _final_answer(row) -> str:
    body = parse_messages(row["text"])[-1][1]
    return re.search(r"Answer: (.+)", body).group(1).strip()


def test_constructed_traces_counts_and_weekday_truth():
    rows = CT.make_rows(seed=26)
    assert len(rows) == 100
    weekdays = [r for r in rows if "day of the week" in parse_messages(r["text"])[0][1]]
    assert weekdays
    names = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    for row in weekdays:
        prompt = parse_messages(row["text"])[0][1]
        y, m, d = map(int, re.search(r"(\d{4})-(\d{2})-(\d{2})", prompt).groups())
        assert _final_answer(row) == names[datetime.date(y, m, d).weekday()]


def test_constructed_compound_and_digitsum_truth():
    rows = CT.make_rows(seed=26)
    for row in rows:
        prompt = parse_messages(row["text"])[0][1]
        final = _final_answer(row)
        if "digits that sum to" in prompt:
            s = int(re.search(r"sum to (\d+)", prompt).group(1))
            brute = sum(1 for n in range(100, 1000) if sum(map(int, str(n))) == s)
            assert final == str(brute)
        elif "grows at" in prompt:
            principal = int(re.search(r"\$(\d+)", prompt).group(1))
            rate = int(re.search(r"at (\d+)%", prompt).group(1))
            years = int(re.search(r"after (\d+) years", prompt).group(1))
            balance = Decimal(principal)
            for _ in range(years):
                interest = (balance * rate / 100).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
                balance += interest
            expected = str(int(balance.quantize(Decimal("1"), rounding=ROUND_HALF_UP)))
            assert final == expected


def test_matplotlib_rows_execute_sample():
    rows = MPL.make_rows(seed=27, per_family=2)
    assert len(rows) == 6
    for row in rows[:3]:
        body = parse_messages(row["text"])[-1][1]
        code = re.search(r"```python\n(.*?)```", body, re.S).group(1)
        assert MPL.execute_candidate(code)
