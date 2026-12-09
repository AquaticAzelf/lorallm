"""Deterministically build the v9 4B masked-loss notebooks from the frozen 2B masked control.

Source of truth is the FROZEN v9 masked control
(``notebooks/kaggle_full_v9_masked_r16.ipynb`` +
``configs/kaggle_full_v9_masked_r16.json``), NOT v8. The 4B control differs
only in the base model id and the run name: same tokenizer/EOS/template,
same masked-loss expansion (14,000 train examples -> 1750 steps at effective
batch 16 x 2 epochs), same pinned stack.

Derived arms (via scripts.derive_run logic, verified by --check, derived
from the new 4B control only):
* v9_4b_masked_r64: lora_rank=64 (lora_alpha stays 32, deliberately).
* v9_4b_masked_lr2e4: learning_rate=2e-4.

Every transform is asserted to hit at least once across the notebook;
a zero-hit transform raises instead of silently no-opping.

    python scripts/build_full_notebook_v9_4b_masked.py            # write all
    python scripts/build_full_notebook_v9_4b_masked.py --check    # verify all
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SOURCE_NOTEBOOK = ROOT / "notebooks" / "kaggle_full_v9_masked_r16.ipynb"
SOURCE_CONFIG = ROOT / "configs" / "kaggle_full_v9_masked_r16.json"
CONTROL_NAME = "v9_4b_masked_r16"
CONTROL_CONFIG_PATH = ROOT / "configs" / "kaggle_full_v9_4b_masked_r16.json"
CONTROL_NOTEBOOK_PATH = ROOT / "notebooks" / "kaggle_full_v9_4b_masked_r16.ipynb"
MODEL_2B = "huihui-ai/Huihui-Qwen3.5-2B-abliterated"
MODEL_4B = "huihui-ai/Huihui-Qwen3.5-4B-abliterated"
MASKED_STEPS = 1750
MASKED_TRAIN_EXAMPLES = 14000

# Derived arms: (name suffix, derive_run overrides). lora_alpha is
# intentionally absent for r64: it stays 32 (see module docstring).
DERIVED_ARMS = (
    ("v9_4b_masked_r64", {"lora_rank": 64}),
    ("v9_4b_masked_lr2e4", {"learning_rate": 2e-4}),
)

TRANSFORMS = (
    (MODEL_2B, MODEL_4B),
    ("kaggle_full_v9_masked_r16", "kaggle_full_v9_4b_masked_r16"),
    ("build_full_notebook_v9_masked.py", "build_full_notebook_v9_4b_masked.py"),
    ("profile v9_masked_r16", "profile v9_4b_masked_r16"),
    ("(v9 r16 control)", "(v9_4b r16 control)"),
)


def _transform(text: str, counts: list[int]) -> str:
    for index, (old, new) in enumerate(TRANSFORMS):
        counts[index] += text.count(old)
        text = text.replace(old, new)
    return text


def build_notebook() -> dict:
    notebook = json.loads(SOURCE_NOTEBOOK.read_text(encoding="utf-8"))
    counts = [0] * len(TRANSFORMS)
    for cell in notebook["cells"]:
        source = cell["source"]
        text = "".join(source) if isinstance(source, list) else str(source)
        cell["source"] = _transform(text, counts).splitlines(keepends=True)
    missed = [TRANSFORMS[i][0] for i, count in enumerate(counts) if count < 1]
    if missed:
        raise RuntimeError(
            "build_full_notebook_v9_4b_masked: transform(s) hit zero times "
            f"(source notebook drifted?): {missed!r}"
        )
    return notebook


def build_config() -> dict:
    config = json.loads(SOURCE_CONFIG.read_text(encoding="utf-8"))
    config["name"] = f"kaggle_full_{CONTROL_NAME}"
    if config.get("model") != MODEL_2B:
        raise RuntimeError(
            "build_full_notebook_v9_4b_masked: frozen masked control config "
            f"model drifted: {config.get('model')!r} != {MODEL_2B!r}"
        )
    config["model"] = MODEL_4B
    return config


def _dump_notebook(notebook: dict) -> str:
    return json.dumps(notebook, indent=1, ensure_ascii=False) + "\n"


def _dump_config(config: dict) -> str:
    return json.dumps(config, indent=2, sort_keys=True) + "\n"


def _derived_expected(name: str, overrides: dict) -> tuple[str, str]:
    from scripts.derive_run import derive

    config, notebook = derive(CONTROL_NAME, name, overrides)
    return _dump_config(config), _dump_notebook(notebook)


def write_all() -> None:
    CONTROL_CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    CONTROL_CONFIG_PATH.write_text(_dump_config(build_config()),
                                   encoding="utf-8", newline="\n")
    CONTROL_NOTEBOOK_PATH.write_text(_dump_notebook(build_notebook()),
                                     encoding="utf-8", newline="\n")
    print(f"wrote {CONTROL_CONFIG_PATH.relative_to(ROOT)} and "
          f"{CONTROL_NOTEBOOK_PATH.relative_to(ROOT)} "
          f"({MASKED_TRAIN_EXAMPLES} examples -> {MASKED_STEPS} steps)")
    from scripts.derive_run import write as derive_write

    for name, overrides in DERIVED_ARMS:
        config, notebook = derive_run_derive(name, overrides)
        derive_write(config, notebook, name)
        print(f"wrote configs/kaggle_full_{name}.json and "
              f"notebooks/kaggle_full_{name}.ipynb")


def derive_run_derive(name: str, overrides: dict):
    from scripts.derive_run import derive

    return derive(CONTROL_NAME, name, overrides)


def check_all() -> None:
    failures: list[str] = []

    def _check(path: Path, expected: str, label: str) -> None:
        actual = path.read_text(encoding="utf-8") if path.is_file() else ""
        if actual != expected:
            failures.append(label)

    _check(CONTROL_CONFIG_PATH, _dump_config(build_config()), "control config")
    _check(CONTROL_NOTEBOOK_PATH, _dump_notebook(build_notebook()),
           "control notebook")
    for name, overrides in DERIVED_ARMS:
        expected_config, expected_notebook = _derived_expected(name, overrides)
        _check(ROOT / "configs" / f"kaggle_full_{name}.json",
               expected_config, f"{name} config")
        _check(ROOT / "notebooks" / f"kaggle_full_{name}.ipynb",
               expected_notebook, f"{name} notebook")
    if failures:
        print("NOTEBOOK/CONFIG DRIFT: regenerate with "
              "scripts/build_full_notebook_v9_4b_masked.py; drifted: "
              + ", ".join(failures), file=sys.stderr)
        raise SystemExit(1)
    print(f"NOTEBOOK IN SYNC: 4B masked control + {len(DERIVED_ARMS)} derived arms "
          f"({MASKED_TRAIN_EXAMPLES} examples -> {MASKED_STEPS} steps)")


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
