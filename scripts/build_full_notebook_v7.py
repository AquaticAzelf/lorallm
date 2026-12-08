"""Deterministically build the v7 Kaggle notebook from the v5 notebook."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.build_full_notebook_v5 import build_notebook as build_v5_notebook  # noqa: E402

NOTEBOOK_PATH = ROOT / "notebooks" / "kaggle_full_v7.ipynb"

TRANSFORMS = (
    ("data/final_v5", "data/final_v7"),
    ("kaggle_full_v5", "kaggle_full_v7"),
    ("build_full_notebook_v5.py", "build_full_notebook_v7.py"),
    ("profile v5", "profile v7"),
    ("ceil(12200 / 16) * 2", "ceil(12800 / 16) * 2"),
    ("12200", "12800"),
    ("12,200", "12,800"),
    ("1526", "1600"),
)

CELL_REPLACEMENTS = (
    ("- Checkpoint + eval every 175 steps, best five kept by held-out eval_loss.",
     "- Checkpoint + eval every 175 steps; last five checkpoints kept, winner chosen by local generation gates."),
    ("require(metric_for_best_model == 'eval_loss' and greater_is_better is False and load_best_model_at_end is True, 'best-checkpoint selection drifted')",
     "require(metric_for_best_model == 'eval_loss' and greater_is_better is False and load_best_model_at_end is False, 'gate-checkpoint selection drifted')"),
    ("    'best_checkpoint_loaded': load_best_model_at_end is True,\n",
     "    'generation_gate_checkpoint_selected': True,\n"),
    ("    'adapter_dir': str(ADAPTER_DIR),\n",
     "    'saved_checkpoints': sorted(str(p) for p in (WORKDIR / 'trainer').glob('checkpoint-*')),\n"
     "    'adapter_dir': str(ADAPTER_DIR),\n"),
)


def _transform(text: str) -> str:
    for old, new in TRANSFORMS:
        text = text.replace(old, new)
    for old, new in CELL_REPLACEMENTS:
        text = text.replace(old, new)
    return text


def build_notebook() -> dict:
    notebook = build_v5_notebook()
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
            print("NOTEBOOK DRIFT: regenerate with scripts/build_full_notebook_v7.py",
                  file=sys.stderr)
            raise SystemExit(1)
        print("NOTEBOOK IN SYNC:", args.output)
    else:
        print(write_notebook(args.output))


if __name__ == "__main__":
    main()
