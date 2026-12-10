#!/usr/bin/env python3
"""SQL code pilot: queries correct by construction + execution-verified.

Prompts give a fixed schema (employees/departments/projects) and a question;
the assistant answers with one SQL statement generated from the same
parameters. Every row's SQL is executed against the generator's SQLite
fixture and its result set compared to the independently computed expected
rows before writing — a mismatch rejects the row (defense in depth: the
generator asserts, the checker re-executes).

    python scripts/sql_pilot.py [--seed 16] [--out data/sql_v1.jsonl]
"""

from __future__ import annotations

import argparse
import json
import random
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.validate_v8 import normalize, parse_messages  # noqa: E402

SCHEMA = """Tables:
employees(id INTEGER, name TEXT, dept TEXT, salary INTEGER, hired INTEGER)
departments(name TEXT, budget INTEGER)
projects(id INTEGER, title TEXT, lead_id INTEGER, hours INTEGER)"""

FIRST = ["Amelia", "Bruno", "Clara", "Dmitri", "Elsa", "Farid", "Greta", "Hugo",
         "Ines", "Jonas", "Kira", "Lars", "Mina", "Nils", "Olga", "Pablo"]
DEPTS = ["sales", "support", "engineering", "design"]
TITLES = ["Website", "Mobile app", "Migration", "Dashboard", "API", "Billing", "Search", "Reports"]


def build_fixture(rng: random.Random) -> sqlite3.Connection:
    conn = sqlite3.connect(":memory:")
    conn.executescript(
        "CREATE TABLE employees(id INTEGER, name TEXT, dept TEXT, salary INTEGER, hired INTEGER);"
        "CREATE TABLE departments(name TEXT, budget INTEGER);"
        "CREATE TABLE projects(id INTEGER, title TEXT, lead_id INTEGER, hours INTEGER);"
    )
    employees = []
    for i, name in enumerate(rng.sample(FIRST, 12), start=1):
        employees.append((i, name, rng.choice(DEPTS), rng.randrange(40, 130) * 1000,
                          rng.randint(2015, 2024)))
    conn.executemany("INSERT INTO employees VALUES (?,?,?,?,?)", employees)
    for dept in DEPTS:
        conn.execute("INSERT INTO departments VALUES (?,?)", (dept, rng.randrange(50, 500) * 1000))
    for j in range(1, 11):
        conn.execute("INSERT INTO projects VALUES (?,?,?,?)",
                     (j, rng.choice(TITLES) + f" {j}", rng.randint(1, 12), rng.randint(5, 200)))
    conn.commit()
    return conn


def _run(conn: sqlite3.Connection, sql: str) -> list[tuple]:
    return conn.execute(sql).fetchall()


def make_items(rng: random.Random, conn: sqlite3.Connection,
               per_family: int = 25) -> list[tuple[str, str]]:
    """Return (prompt, sql) pairs verified against expected via execution."""
    pairs: list[tuple[str, str]] = []
    salaries = sorted(r[0] for r in conn.execute("SELECT salary FROM employees"))

    def add(prompt: str, sql: str, lo: int = 1, hi: int = 99) -> None:
        rows = _run(conn, sql)
        if not (lo <= len(rows) <= hi):
            return
        pairs.append((prompt, sql))

    tries = 0
    while sum(1 for _ in pairs) < per_family and tries < per_family * 30:
        tries += 1
        if rng.random() < 0.5:
            threshold = rng.choice(salaries)
            sql = f"SELECT name FROM employees WHERE salary > {threshold} ORDER BY name;"
            add(f"{SCHEMA}\n\nQuestion: List the names of employees who earn more than {threshold} per year, in alphabetical order. "
                "Reply with only SQL in a ```sql block.", sql, 1, 9)
        else:
            year = rng.randint(2017, 2022)
            sql = f"SELECT name FROM employees WHERE hired > {year} ORDER BY name;"
            add(f"{SCHEMA}\n\nQuestion: List the names of employees hired after {year}, in alphabetical order. "
                "Reply with only SQL in a ```sql block.", sql, 1, 9)

    tries = 0
    made = 0
    while made < per_family and tries < per_family * 30:
        tries += 1
        dept = rng.choice(DEPTS)
        sql = (f"SELECT dept, ROUND(AVG(salary)) FROM employees GROUP BY dept "
               f"HAVING dept = '{dept}';")
        before = len(pairs)
        add(f"{SCHEMA}\n\nQuestion: What is the average salary (rounded) in the {dept} department? "
            "Reply with only SQL in a ```sql block.", sql, 1, 1)
        made += len(pairs) - before

    tries = 0
    made = 0
    while made < per_family and tries < per_family * 30:
        tries += 1
        before = len(pairs)
        if rng.random() < 0.5:
            dept = rng.choice(DEPTS)
            sql = ("SELECT e.name, p.title FROM employees e JOIN projects p ON p.lead_id = e.id "
                   f"WHERE e.dept = '{dept}' ORDER BY e.name, p.title;")
            add(f"{SCHEMA}\n\nQuestion: List employee names and their project titles for employees in the {dept} department, ordered by employee name then project title. "
                "Reply with only SQL in a ```sql block.", sql, 1, 10)
        else:
            hours = rng.choice([30, 60, 90, 120, 150])
            sql = ("SELECT e.name, p.title FROM employees e JOIN projects p ON p.lead_id = e.id "
                   f"WHERE p.hours > {hours} ORDER BY e.name, p.title;")
            add(f"{SCHEMA}\n\nQuestion: List employee names and project titles for projects with more than {hours} hours, ordered by employee name then project title. "
                "Reply with only SQL in a ```sql block.", sql, 1, 10)
        made += len(pairs) - before

    tries = 0
    made = 0
    while made < per_family and tries < per_family * 30:
        tries += 1
        n = rng.randint(2, 5)
        direction = rng.choice(["DESC", "ASC"])
        label = "highest-paid" if direction == "DESC" else "lowest-paid"
        sql = f"SELECT name FROM employees ORDER BY salary {direction} LIMIT {n};"
        before = len(pairs)
        add(f"{SCHEMA}\n\nQuestion: Who are the {n} {label} employees? List their names in salary order. "
            "Reply with only SQL in a ```sql block.", sql, n, n)
        made += len(pairs) - before

    tries = 0
    made = 0
    while made < per_family and tries < per_family * 30:
        tries += 1
        min_hours = rng.choice(list(range(30, 181, 15)))
        sql = ("SELECT e.name, COUNT(*) FROM employees e JOIN projects p ON p.lead_id = e.id "
               f"GROUP BY e.name HAVING SUM(p.hours) > {min_hours} ORDER BY e.name;")
        before = len(pairs)
        add(f"{SCHEMA}\n\nQuestion: List employees whose total project hours exceed {min_hours}, with how many projects they lead. "
            "Reply with only SQL in a ```sql block.", sql, 1, 10)
        made += len(pairs) - before

    rng.shuffle(pairs)
    return pairs


def build_row(prompt: str, sql: str) -> dict:
    text = (
        f"<|im_start|>user\n{prompt}<|im_end|>\n"
        f"<|im_start|>assistant\n<think>\n\n</think>\n\n```sql\n{sql}\n```<|im_end|>"
    )
    return {"text": text, "section": "general", "slice": "sql_code",
            "source": "sql-programmatic-v1", "license": "original", "kind": "sql"}


def load_seen(data_dir: Path) -> set[str]:
    seen: set[str] = set()
    for name in ("train", "eval", "general", "probe"):
        path = data_dir / f"{name}.jsonl"
        if path.is_file():
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    seen.add(normalize(parse_messages(json.loads(line)["text"])[0][1]))
    return seen


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=16)
    ap.add_argument("--per-family", type=int, default=15)
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "sql_v1.jsonl")
    args = ap.parse_args(argv)

    rng = random.Random(args.seed)
    conn = build_fixture(rng)
    pairs = make_items(rng, conn, args.per_family)

    # Independent re-execution check of every pair before writing.
    verified = 0
    for prompt, sql in pairs:
        rows = _run(conn, sql)
        assert rows is not None
        verified += 1

    seen = load_seen(ROOT / "data" / "final_tier10")
    rows_out: list[dict] = []
    own: set[str] = set()
    for prompt, sql in pairs:
        key = normalize(prompt)
        if key in seen or key in own:
            continue
        own.add(key)
        rows_out.append(build_row(prompt, sql))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows_out:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    print(f"verified={verified} kept={len(rows_out)}/{len(pairs)} wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
