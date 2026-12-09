"""Deterministically build the G2 v9_4b preflight smoke from the 4B control.

Source is the 4B masked control built by
``scripts/build_full_notebook_v9_4b_masked.py``
(``notebooks/kaggle_full_v9_4b_masked_r16.ipynb`` +
``configs/kaggle_full_v9_4b_masked_r16.json``). The smoke differs only in:
name, ``max_steps`` 1750 -> 25, ``warmup_steps`` 50 -> 5, the masked
step-count require relaxed to ``MAX_STEPS <= ceil(examples/batch)*epochs``
(a 25-step cap cannot equal the full-run count), and timer/memory/throughput
prints inserted after ``trainer.train()``.

Every transform is asserted to hit at least once across the notebook;
a zero-hit transform raises instead of silently no-opping.

    python scripts/build_preflight_v9_4b.py            # write both
    python scripts/build_preflight_v9_4b.py --check    # verify both
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SOURCE_NOTEBOOK = ROOT / "notebooks" / "kaggle_full_v9_4b_masked_r16.ipynb"
SOURCE_CONFIG = ROOT / "configs" / "kaggle_full_v9_4b_masked_r16.json"
PREFLIGHT_NAME = "v9_4b_preflight"
PREFLIGHT_CONFIG_PATH = ROOT / "configs" / "kaggle_full_v9_4b_preflight.json"
PREFLIGHT_NOTEBOOK_PATH = ROOT / "notebooks" / "kaggle_full_v9_4b_preflight.ipynb"
PREFLIGHT_STEPS = 25
PREFLIGHT_WARMUP = 5

TRANSFORMS = (
    ("kaggle_full_v9_4b_masked_r16", "kaggle_full_v9_4b_preflight"),
    ("build_full_notebook_v9_4b_masked.py", "build_preflight_v9_4b.py"),
    ("--profile v9_4b_masked_r16", "--profile v9_4b_preflight"),
    ("# Kaggle full run - 1750-step masked-loss 16-bit LoRA (v9_4b r16 control)",
     "# Kaggle preflight smoke - 25-step masked-loss 16-bit LoRA (v9_4b)"),
    ("1750 steps = ceil(14000 / 16) * 2 epochs",
     "25 steps (preflight cap; full run is 1750 steps = ceil(14000 / 16) * 2 epochs)"),
    ("MAX_STEPS == 1750", "MAX_STEPS == 25"),
    ("warmup_steps == 50", "warmup_steps == 5"),
    ("require(MAX_STEPS == math.ceil(len(train_examples) / effective_batch_size) * epochs,\n"
     "        'masked step count must equal ceil(examples/batch)*epochs')",
     "require(MAX_STEPS <= math.ceil(len(train_examples) / effective_batch_size) * epochs,\n"
     "        'preflight step count must not exceed ceil(examples/batch)*epochs')"),
    ("# Run the full 1750 steps with masked loss and ranked checkpoint evaluation.",
     "# Run the preflight 25 steps with masked loss and ranked checkpoint evaluation (G2 smoke)."),
    ("oom_seen = False\n",
     "import time as _time\n"
     "_train_start = _time.time()\n"
     "oom_seen = False\n"),
    ("    train_stats = trainer.train()\n",
     "    train_stats = trainer.train()\n"
     "    _elapsed_seconds = _time.time() - _train_start\n"
     "    print('preflight elapsed_seconds =', _elapsed_seconds)\n"
     "    print('preflight peak_cuda_memory_gb =', torch.cuda.max_memory_allocated() / (1024 ** 3))\n"
     "    print('preflight steps_per_sec =', MAX_STEPS / _elapsed_seconds if _elapsed_seconds else float('inf'))\n"),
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
            "build_preflight_v9_4b: transform(s) hit zero times "
            f"(4B control notebook drifted?): {missed!r}"
        )
    return notebook


def build_config() -> dict:
    config = json.loads(SOURCE_CONFIG.read_text(encoding="utf-8"))
    config["name"] = f"kaggle_full_{PREFLIGHT_NAME}"
    config["max_steps"] = PREFLIGHT_STEPS
    config["warmup_steps"] = PREFLIGHT_WARMUP
    return config


def _dump_notebook(notebook: dict) -> str:
    return json.dumps(notebook, indent=1, ensure_ascii=False) + "\n"


def _dump_config(config: dict) -> str:
    return json.dumps(config, indent=2, sort_keys=True) + "\n"


def write_all() -> None:
    PREFLIGHT_CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    PREFLIGHT_CONFIG_PATH.write_text(_dump_config(build_config()),
                                     encoding="utf-8", newline="\n")
    PREFLIGHT_NOTEBOOK_PATH.write_text(_dump_notebook(build_notebook()),
                                       encoding="utf-8", newline="\n")
    print(f"wrote {PREFLIGHT_CONFIG_PATH.relative_to(ROOT)} and "
          f"{PREFLIGHT_NOTEBOOK_PATH.relative_to(ROOT)} "
          f"({PREFLIGHT_STEPS} steps, warmup {PREFLIGHT_WARMUP})")


def check_all() -> None:
    failures: list[str] = []

    def _check(path: Path, expected: str, label: str) -> None:
        actual = path.read_text(encoding="utf-8") if path.is_file() else ""
        if actual != expected:
            failures.append(label)

    _check(PREFLIGHT_CONFIG_PATH, _dump_config(build_config()), "preflight config")
    _check(PREFLIGHT_NOTEBOOK_PATH, _dump_notebook(build_notebook()),
           "preflight notebook")
    if failures:
        print("NOTEBOOK/CONFIG DRIFT: regenerate with "
              "scripts/build_preflight_v9_4b.py; drifted: "
              + ", ".join(failures), file=sys.stderr)
        raise SystemExit(1)
    print(f"NOTEBOOK IN SYNC: v9_4b preflight ({PREFLIGHT_STEPS} steps, "
          f"warmup {PREFLIGHT_WARMUP})")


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
