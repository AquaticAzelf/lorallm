"""Deterministically build the v5 Kaggle notebook from the v4 notebook."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.build_full_notebook_v4 import build_notebook as build_v4_notebook  # noqa: E402

NOTEBOOK_PATH = ROOT / "notebooks" / "kaggle_full_v5.ipynb"

TRANSFORMS = (
    ("data/final_v4", "data/final_v5"),
    ("kaggle_full_v4", "kaggle_full_v5"),
    ("build_full_notebook_v2.py", "build_full_notebook_v5.py"),
    ("profile v2", "profile v5"),
    ("every 50 steps", "every 175 steps"),
    ("v2 rows are pre-rendered", "v5 rows are pre-rendered"),
    ("ceil(14700 / 16) * 2", "ceil(12200 / 16) * 2"),
    ("14700", "12200"),
    ("14,700", "12,200"),
    ("1838", "1526"),
)


def _transform(text: str) -> str:
    for old, new in TRANSFORMS:
        text = text.replace(old, new)
    return text


def build_notebook() -> dict:
    notebook = build_v4_notebook()
    for cell in notebook["cells"]:
        cell["source"] = [_transform(line) for line in cell["source"]]
    return notebook


def write_notebook(path: Path | str | None = None) -> Path:
    target = Path(path) if path is not None else NOTEBOOK_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(build_notebook(), indent=1, ensure_ascii=False) + "\n",
        encoding="utf-8", newline="\n",
    )
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=NOTEBOOK_PATH)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    expected = json.dumps(build_notebook(), indent=1, ensure_ascii=False) + "\n"
    if args.check:
        actual = args.output.read_text(encoding="utf-8") if args.output.is_file() else ""
        if actual != expected:
            print("NOTEBOOK DRIFT: regenerate with scripts/build_full_notebook_v5.py",
                  file=sys.stderr)
            raise SystemExit(1)
        print("NOTEBOOK IN SYNC:", args.output)
    else:
        print(write_notebook(args.output))


if __name__ == "__main__":
    main()