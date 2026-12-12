#!/usr/bin/env python3
"""Derive the Tier-4 masked training arm from the 4B masked r16 control.

Source of truth is ``v9_4b_masked_r16`` (configs/kaggle_full_v9_4b_masked_r16.json
+ notebooks/kaggle_full_v9_4b_masked_r16.ipynb). The Tier-4 arm changes only
the data (final_tier4: 15,023 rendered rows -> 16,583 masked examples ->
2,074 steps at effective batch 16 x 2 epochs) and the run name; every
transform is asserted to hit at least once across the notebook.

    python scripts/build_tier4_arm.py            # write arm
    python scripts/build_tier4_arm.py --check    # verify sync
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SOURCE_NAME = "v9_4b_masked_r16"
ARM_NAME = "v9_4b_masked_tier4"
SOURCE_CONFIG_PATH = ROOT / "configs" / f"kaggle_full_{SOURCE_NAME}.json"
SOURCE_NOTEBOOK_PATH = ROOT / "notebooks" / f"kaggle_full_{SOURCE_NAME}.ipynb"
ARM_CONFIG_PATH = ROOT / "configs" / f"kaggle_full_{ARM_NAME}.json"
ARM_NOTEBOOK_PATH = ROOT / "notebooks" / f"kaggle_full_{ARM_NAME}.ipynb"

MASKED_EXAMPLES = 16583
MASKED_STEPS = 2074
RENDERED_ROWS = 15023

TRANSFORMS = (
    (f"kaggle_full_{SOURCE_NAME}", f"kaggle_full_{ARM_NAME}"),
    ("data/final_v8/", "data/final_tier4/"),
    ("14000", str(MASKED_EXAMPLES)),
    ("1750", str(MASKED_STEPS)),
    ("13,100 rendered rows", f"{RENDERED_ROWS:,} rendered rows"),
    ("13100", str(RENDERED_ROWS)),
    ("(v9_4b r16 control)", "(v9_4b tier4-data arm)"),
)


def _transform(text: str, counts: list[int]) -> str:
    for index, (old, new) in enumerate(TRANSFORMS):
        counts[index] += text.count(old)
        text = text.replace(old, new)
    return text


def build_notebook() -> dict:
    notebook = json.loads(SOURCE_NOTEBOOK_PATH.read_text(encoding="utf-8"))
    counts = [0] * len(TRANSFORMS)
    for cell in notebook["cells"]:
        source = cell["source"]
        text = "".join(source) if isinstance(source, list) else str(source)
        cell["source"] = _transform(text, counts).splitlines(keepends=True)
    missed = [TRANSFORMS[i][0] for i, count in enumerate(counts) if count < 1]
    if missed:
        raise RuntimeError(
            "build_tier4_arm: transform(s) hit zero times "
            f"(source notebook drifted?): {missed!r}"
        )
    return notebook


def build_config() -> dict:
    config = json.loads(SOURCE_CONFIG_PATH.read_text(encoding="utf-8"))
    if config.get("dataset") != "data/final_v8/train.jsonl" or config.get("max_steps") != 1750:
        raise RuntimeError(
            "build_tier4_arm: source control config drifted: "
            f"dataset={config.get('dataset')!r} max_steps={config.get('max_steps')!r}"
        )
    config["name"] = f"kaggle_full_{ARM_NAME}"
    config["dataset"] = "data/final_tier4/train.jsonl"
    config["eval_dataset"] = "data/final_tier4/eval.jsonl"
    config["max_steps"] = MASKED_STEPS
    return config


def _dump_notebook(notebook: dict) -> str:
    return json.dumps(notebook, indent=1, ensure_ascii=False) + "\n"


def _dump_config(config: dict) -> str:
    return json.dumps(config, indent=2, sort_keys=True) + "\n"


def write_all() -> None:
    ARM_CONFIG_PATH.write_text(_dump_config(build_config()),
                               encoding="utf-8", newline="\n")
    ARM_NOTEBOOK_PATH.write_text(_dump_notebook(build_notebook()),
                                 encoding="utf-8", newline="\n")
    print(f"wrote {ARM_CONFIG_PATH.relative_to(ROOT)} and "
          f"{ARM_NOTEBOOK_PATH.relative_to(ROOT)} "
          f"({MASKED_EXAMPLES} examples -> {MASKED_STEPS} steps)")


def check_all() -> None:
    failures: list[str] = []

    def _check(path: Path, expected: str, label: str) -> None:
        actual = path.read_text(encoding="utf-8") if path.is_file() else ""
        if actual != expected:
            failures.append(label)

    _check(ARM_CONFIG_PATH, _dump_config(build_config()), "tier4 config")
    _check(ARM_NOTEBOOK_PATH, _dump_notebook(build_notebook()), "tier4 notebook")
    if failures:
        print("NOTEBOOK/CONFIG DRIFT: regenerate with "
              "scripts/build_tier4_arm.py; drifted: "
              + ", ".join(failures), file=sys.stderr)
        raise SystemExit(1)
    print(f"NOTEBOOK IN SYNC: {ARM_NAME} "
          f"({MASKED_EXAMPLES} examples -> {MASKED_STEPS} steps)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.check:
        check_all()
    else:
        write_all()


if __name__ == "__main__":
    main()
