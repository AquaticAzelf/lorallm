"""Deterministically build the v9 masked-loss notebooks from the v8 notebook.

The v9 masked control (r16) differs from v8 in exactly one recipe aspect:
the loss is masked to assistant turns via prompt/completion expansion
(``scripts/masked_dataset.py`` + ``completion_only_loss=True``). Expanding
13,100 rendered rows per assistant turn yields 14,000 train examples
(12,500 single-turn + 300x2 error_recovery + 300x3 multi_part) and 440
eval examples, so the run is ceil(14000 / 16) * 2 epochs = 1750 steps.
Epochs (2), effective batch (16), checkpoint/eval cadence (200) and
checkpoint retention (save_total_limit=5, generation-gate selection) are
unchanged from v8. Library versions are pinned to the train-venv stack
(unsloth 2026.11.12, transformers 5.17.0, trl 1.15.0, peft 0.22.0).

Derived arms (via scripts.derive_run logic, verified by --check):
* v9_masked_r64: lora_rank=64. DECISION: lora_alpha stays 32 (unscaled,
  same as every other arm) for one-change comparability -- rank and
  effective scale (alpha/r) change together, deliberately recorded here.
* v9_masked_lr2e4: learning_rate=2e-4.

    python scripts/build_full_notebook_v9_masked.py            # write all
    python scripts/build_full_notebook_v9_masked.py --check    # verify all
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SOURCE_NOTEBOOK = ROOT / "notebooks" / "kaggle_full_v8.ipynb"
SOURCE_CONFIG = ROOT / "configs" / "kaggle_full_v8.json"
CONTROL_NAME = "v9_masked_r16"
CONTROL_CONFIG_PATH = ROOT / "configs" / "kaggle_full_v9_masked_r16.json"
CONTROL_NOTEBOOK_PATH = ROOT / "notebooks" / "kaggle_full_v9_masked_r16.ipynb"
MASKED_STEPS = 1750
MASKED_TRAIN_EXAMPLES = 14000
MASKED_EVAL_EXAMPLES = 440

# Derived arms: (name suffix, derive_run overrides). lora_alpha is
# intentionally absent for r64: it stays 32 (see module docstring).
DERIVED_ARMS = (
    ("v9_masked_r64", {"lora_rank": 64}),
    ("v9_masked_lr2e4", {"learning_rate": 2e-4}),
)

TRANSFORMS = (
    # --- specific, multi-line-aware replacements first ---
    ("# Kaggle full run - 1638-step 16-bit LoRA",
     "# Kaggle full run - 1750-step masked-loss 16-bit LoRA (v9 r16 control)"),
    ("1638 steps = ceil(13100 / 16) * 2 epochs",
     "1750 steps = ceil(14000 / 16) * 2 epochs (13,100 rendered rows expanded "
     "to one masked example per assistant turn)"),
    ("- Template/EOS pinned:",
     "- Masked loss: user/tool-result tokens are label -100; every assistant "
     "turn trains (`scripts/masked_dataset.py`, `completion_only_loss=True`).\n"
     "- Template/EOS pinned:"),
    ("require(MAX_STEPS == 1638, 'full run must be exactly 1638 steps')",
     "require(MAX_STEPS == 1750, 'masked full run must be exactly 1750 steps')"),
    ("# Install Transformers v5 + Unsloth with allowlisted flags only.",
     "# Install the pinned stack (train-venv versions) with allowlisted flags only."),
    ("'unsloth', 'transformers==5.2.0',",
     "'unsloth==2026.11.12', 'transformers==5.17.0', 'trl==1.15.0', 'peft==0.22.0',"),
    ("print('transformers =', transformers.__version__)\n"
     "require(transformers.__version__.split('.')[0] == '5', 'Transformers v5 is required')",
     "print('transformers =', transformers.__version__)\n"
     "require(transformers.__version__ == '5.17.0', 'pinned Transformers 5.17.0 required')\n"
     "import peft\n"
     "import trl\n"
     "import unsloth\n"
     "print('trl =', trl.__version__)\n"
     "print('peft =', peft.__version__)\n"
     "print('unsloth =', unsloth.__version__)\n"
     "require(trl.__version__ == '1.15.0', 'pinned TRL 1.15.0 required')\n"
     "require(peft.__version__ == '0.22.0', 'pinned PEFT 0.22.0 required')\n"
     "require(unsloth.__version__ == '2026.11.12', 'pinned Unsloth 2026.11.12 required')"),
    ("for rel in (CONFIG_REL, chat_template_file, dataset_rel, eval_dataset_rel):",
     "for rel in (CONFIG_REL, chat_template_file, dataset_rel, eval_dataset_rel,\n"
     "            'scripts/masked_dataset.py'):"),
    ("# Run the full 1638 steps with ranked checkpoint evaluation.",
     "# Run the full 1750 steps with masked loss and ranked checkpoint evaluation."),
    ("train_dataset = Dataset.from_list([{'text': text} for text in rendered_texts])\n"
     "eval_dataset = Dataset.from_list([{'text': text} for text in rendered_eval_texts])",
     "sys.path.insert(0, str(WORKDIR))\n"
     "from scripts.masked_dataset import expand_rendered_texts\n"
     "train_examples = expand_rendered_texts(rendered_texts, eos_token=eos_token)\n"
     "eval_examples = expand_rendered_texts(rendered_eval_texts, eos_token=eos_token)\n"
     f"require(len(train_examples) == {MASKED_TRAIN_EXAMPLES}, 'masked train example count drift')\n"
     f"require(len(eval_examples) == {MASKED_EVAL_EXAMPLES}, 'masked eval example count drift')\n"
     "require(MAX_STEPS == math.ceil(len(train_examples) / effective_batch_size) * epochs,\n"
     "        'masked step count must equal ceil(examples/batch)*epochs')\n"
     "train_dataset = Dataset.from_list(train_examples)\n"
     "eval_dataset = Dataset.from_list(eval_examples)"),
    ("        dataset_text_field='text',\n"
     "        max_length=max_seq_length,\n"
     "        packing=False,",
     "        max_length=max_seq_length,\n"
     "        packing=False,\n"
     "        completion_only_loss=True,\n"
     "        assistant_only_loss=False,"),
    ("    'template_parses': len(rendered_texts) == 13100 and len(rendered_eval_texts) == 320,",
     "    'template_parses': len(rendered_texts) == 13100 and len(rendered_eval_texts) == 320,\n"
     f"    'masked_examples': len(train_examples) == {MASKED_TRAIN_EXAMPLES} and len(eval_examples) == {MASKED_EVAL_EXAMPLES},\n"
     "    'completions_end_with_eos': all(ex['completion'].endswith(eos_token) for ex in train_examples),"),
    ("    'steps': MAX_STEPS,",
     "    'steps': MAX_STEPS,\n"
     "    'train_examples': len(train_examples),\n"
     "    'eval_examples': len(eval_examples),"),
    # --- generic leftovers ---
    ("1638-step", "1750-step"),
    ("1638 steps", "1750 steps"),
    ("build_full_notebook_v8.py", "build_full_notebook_v9_masked.py"),
    ("profile v8", "profile v9_masked_r16"),
    ("kaggle_full_v8", "kaggle_full_v9_masked_r16"),
)


def _transform(text: str) -> str:
    for old, new in TRANSFORMS:
        text = text.replace(old, new)
    return text


def build_notebook() -> dict:
    notebook = json.loads(SOURCE_NOTEBOOK.read_text(encoding="utf-8"))
    for cell in notebook["cells"]:
        source = cell["source"]
        text = "".join(source) if isinstance(source, list) else str(source)
        cell["source"] = _transform(text).splitlines(keepends=True)
    return notebook


def build_config() -> dict:
    config = json.loads(SOURCE_CONFIG.read_text(encoding="utf-8"))
    config["name"] = f"kaggle_full_{CONTROL_NAME}"
    config["max_steps"] = MASKED_STEPS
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
              "scripts/build_full_notebook_v9_masked.py; drifted: "
              + ", ".join(failures), file=sys.stderr)
        raise SystemExit(1)
    print(f"NOTEBOOK IN SYNC: masked control + {len(DERIVED_ARMS)} derived arms "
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
