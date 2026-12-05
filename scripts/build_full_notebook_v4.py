"""Deterministically build the v4 Kaggle notebook from the v3 notebook."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.build_full_notebook_v3 import build_notebook as build_v3_notebook  # noqa: E402

NOTEBOOK_PATH = ROOT / "notebooks" / "kaggle_full_v4.ipynb"

TRANSFORMS = (
    ("data/final_v3", "data/final_v4"),
    ("kaggle_full_v3", "kaggle_full_v4"),
    ("ceil(14000 / 16) * 2", "ceil(14700 / 16) * 2"),
    ("14000", "14700"),
    ("14,000", "14,700"),
    ("1750", "1838"),
)


def _transform(text: str) -> str:
    for old, new in TRANSFORMS:
        text = text.replace(old, new)
    return text


def build_notebook() -> dict:
    notebook = build_v3_notebook()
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
            print("NOTEBOOK DRIFT: regenerate with scripts/build_full_notebook_v4.py",
                  file=sys.stderr)
            raise SystemExit(1)
        print("NOTEBOOK IN SYNC:", args.output)
    else:
        print(write_notebook(args.output))


if __name__ == "__main__":
    main()