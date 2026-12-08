"""Deterministically build the v8 Kaggle notebook from the v7 notebook."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SOURCE = ROOT / "notebooks" / "kaggle_full_v7.ipynb"
NOTEBOOK_PATH = ROOT / "notebooks" / "kaggle_full_v8.ipynb"

TRANSFORMS = (
    ("require(MAX_STEPS == 1600, 'full run must be exactly 1600 steps')",
     "require(MAX_STEPS == 1638, 'full run must be exactly 1638 steps')"),
    ("eval_steps == 175 and save_steps == 175",
     "eval_steps == 200 and save_steps == 200"),
    ("'checkpoint/eval cadence must be 175 steps'",
     "'checkpoint/eval cadence must be 200 steps'"),
    ("len(rendered_eval_texts) == 140", "len(rendered_eval_texts) == 320"),
    ("len(eval_records) == 140", "len(eval_records) == 320"),
    ("kaggle_full_v7", "kaggle_full_v8"),
    ("build_full_notebook_v7.py", "build_full_notebook_v8.py"),
    ("profile v7", "profile v8"),
    ("data/final_v7", "data/final_v8"),
    ("1600-step", "1638-step"),
    ("1600 steps", "1638 steps"),
    ("ceil(12800 / 16) * 2", "ceil(13100 / 16) * 2"),
    ("12,800", "13,100"),
    ("12800", "13100"),
    ("175 steps", "200 steps"),
)


def _transform(text: str) -> str:
    for old, new in TRANSFORMS:
        text = text.replace(old, new)
    return text


def build_notebook() -> dict:
    notebook = json.loads(SOURCE.read_text(encoding="utf-8"))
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
            print("NOTEBOOK DRIFT: regenerate with scripts/build_full_notebook_v8.py",
                  file=sys.stderr)
            raise SystemExit(1)
        print("NOTEBOOK IN SYNC:", args.output)
    else:
        print(write_notebook(args.output))


if __name__ == "__main__":
    main()
