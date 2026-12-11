#!/usr/bin/env python3
"""Matplotlib chart-code pilot: candidate code executed to verify.

Generates chart requests (line/bar/scatter with explicit data, title and
axis labels) and the corresponding matplotlib code from the same spec.
Every candidate is executed headlessly (Agg) with the system python +
matplotlib installed under .superpowers/pylibs; rows are kept only if
execution succeeds and produces a non-trivial PNG. Execution runs in a
temp directory with a timeout; code is generator-built templates only.

    python scripts/matplotlib_pilot.py [--seed 27] [--out data/matplotlib_v1.jsonl]
"""

from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.validate_v8 import normalize, parse_messages  # noqa: E402

SYSTEM_PYTHON = r"C:\Python314\python.exe"
PYLIBS = ROOT / ".superpowers" / "pylibs"

MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun"]
PRODUCTS = ["Apples", "Oranges", "Pears", "Plums", "Figs", "Dates"]


def line_chart(rng: random.Random) -> tuple[str, str]:
    months = rng.sample(MONTHS, rng.randint(4, 6))
    values = [rng.randint(3, 30) for _ in months]
    title = rng.choice(["Monthly temperature", "Weekly rainfall", "Daily visitors", "Sales by month"])
    prompt = (f"Write Python code using matplotlib to make a line chart of {title.lower()} "
              f"for {', '.join(months)} with values {values}. Title the chart '{title}', label the axes "
              "'Month' and 'Value', and save the figure to 'chart.png'. Reply with only Python code in a ```python block.")
    code = (
        "import matplotlib.pyplot as plt\n\n"
        f"months = {months!r}\nvalues = {values!r}\n"
        "plt.figure()\nplt.plot(months, values, marker='o')\n"
        f"plt.title({title!r})\nplt.xlabel('Month')\nplt.ylabel('Value')\n"
        "plt.tight_layout()\nplt.savefig('chart.png')"
    )
    return prompt, code


def bar_chart(rng: random.Random) -> tuple[str, str]:
    labels = rng.sample(PRODUCTS, rng.randint(3, 5))
    values = [rng.randint(5, 40) for _ in labels]
    prompt = (f"Write Python code using matplotlib to make a bar chart of fruit counts: "
              f"{', '.join(f'{label}={value}' for label, value in zip(labels, values))}. "
              "Title it 'Fruit counts' and save the figure to 'chart.png'. "
              "Reply with only Python code in a ```python block.")
    code = (
        "import matplotlib.pyplot as plt\n\n"
        f"labels = {labels!r}\nvalues = {values!r}\n"
        "plt.figure()\nplt.bar(labels, values)\n"
        "plt.title('Fruit counts')\nplt.tight_layout()\nplt.savefig('chart.png')"
    )
    return prompt, code


def scatter_plot(rng: random.Random) -> tuple[str, str]:
    points = [(rng.randint(1, 20), rng.randint(1, 20)) for _ in range(rng.randint(5, 8))]
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    prompt = (f"Write Python code using matplotlib to make a scatter plot of these (x, y) points: {points}. "
              "Label the axes 'X' and 'Y' and save the figure to 'chart.png'. "
              "Reply with only Python code in a ```python block.")
    code = (
        "import matplotlib.pyplot as plt\n\n"
        f"xs = {xs!r}\nys = {ys!r}\n"
        "plt.figure()\nplt.scatter(xs, ys)\n"
        "plt.xlabel('X')\nplt.ylabel('Y')\n"
        "plt.tight_layout()\nplt.savefig('chart.png')"
    )
    return prompt, code


BUILDERS = [(line_chart, 20), (bar_chart, 20), (scatter_plot, 20)]


def execute_candidate(code: str) -> bool:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(PYLIBS)
    env["MPLBACKEND"] = "Agg"
    with tempfile.TemporaryDirectory() as tmp:
        script = Path(tmp) / "chart_code.py"
        script.write_text(code, encoding="utf-8")
        try:
            proc = subprocess.run([SYSTEM_PYTHON, str(script)], cwd=tmp, env=env,
                                  capture_output=True, text=True, timeout=60)
        except subprocess.TimeoutExpired:
            return False
        png = Path(tmp) / "chart.png"
        return proc.returncode == 0 and png.is_file() and png.stat().st_size > 2000


def _row(prompt: str, code: str) -> dict:
    text = (
        f"<|im_start|>user\n{prompt}<|im_end|>\n"
        f"<|im_start|>assistant\n<think>\n\n</think>\n\n```python\n{code}\n```<|im_end|>"
    )
    return {"text": text, "section": "general", "slice": "matplotlib_code",
            "source": "matplotlib-programmatic-v1", "license": "original", "kind": "mpl"}


def make_rows(seed: int = 27, per_family: int | None = None) -> list[dict]:
    rng = random.Random(seed)
    rows = []
    for builder, default_count in BUILDERS:
        count = per_family if per_family is not None else default_count
        kept_for_family = 0
        attempts = 0
        while kept_for_family < count and attempts < count * 4:
            attempts += 1
            prompt, code = builder(rng)
            if execute_candidate(code):
                rows.append(_row(prompt, code))
                kept_for_family += 1
    rng.shuffle(rows)
    return rows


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
    ap.add_argument("--seed", type=int, default=27)
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "matplotlib_v1.jsonl")
    args = ap.parse_args(argv)

    rows = make_rows(args.seed)
    seen = load_seen(ROOT / "data" / "final_tier12")
    kept, own = [], set()
    for row in rows:
        key = normalize(parse_messages(row["text"])[0][1])
        if key in seen or key in own:
            continue
        own.add(key)
        kept.append(row)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8", newline="\n") as handle:
        for row in kept:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    print(f"kept={len(kept)}/{len(rows)} wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
