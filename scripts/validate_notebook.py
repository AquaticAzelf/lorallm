"""Static, local validation of the exact Kaggle notebook source to be submitted.

This is the direct defense against the two prior 16-hour queue losses (a broken
quote in a code cell and a deprecated CLI flag). It never contacts Kaggle. It:

* parses every code cell with :func:`ast.parse`;
* rejects any CLI flag outside a small allowlist of primary-source-verified flags;
* verifies cell ordering (config/setup and data-copy cells before training);
* verifies every workspace-relative path referenced by the notebook exists;
* checks config parity against the pinned preflight/full config, the pinned full
  run recipe, and the pinned smoke truncation policy;
* verifies the byte-pinned Qwen3.5 template SHA-256 locally;
* checks that all 31 custom keys are actually consumed by the notebook;
* checks the local mirror of the notebook's Kaggle ``INPUT_ROOT`` layout.

Two profiles are supported:

* ``preflight``: ``notebooks/kaggle_preflight.ipynb`` vs
  ``configs/kaggle_preflight.json`` (20 steps, warmup 2);
* ``full``: ``notebooks/kaggle_full.ipynb`` vs ``configs/kaggle_full.json``
  (2073 steps, warmup 50). This is the only submittable full-run artifact.

The canonical report is written only when validating the default notebook for a
profile, or when ``--report`` is explicitly supplied; throwaway ``--path``
copies never clobber it. Parity exceptions for the preflight profile are
``name``, ``max_steps`` (20), and ``warmup_steps`` (2); every other key must
equal the pinned full config.

CLI flag allowlist — every entry verified against a primary source on 2026-11-28:

* ``-m``: https://docs.python.org/3/using/cmdline.html (``python -m module-name``)
* ``--disable-pip-version-check``, ``--no-cache-dir``:
  https://pip.pypa.io/en/stable/cli/pip/ (General Options)
* ``--upgrade``: https://pip.pypa.io/en/stable/cli/pip_install/ (Options)

``--use-deprecated`` is intentionally excluded: pip documents it as enabling
functionality that will be removed in the future. Unknown flags fail closed.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:  # allow ``python scripts/validate_notebook.py``
    sys.path.insert(0, str(ROOT))

from scripts.check_input_layout import check_layout  # noqa: E402

PREFLIGHT_CONFIG_PATH = ROOT / "configs" / "kaggle_preflight.json"
FULL_CONFIG_PATH = ROOT / "configs" / "kaggle_full.json"
SMOKE_CONFIG_PATH = ROOT / "configs" / "smoke_local.json"
NOTEBOOK_PATH = ROOT / "notebooks" / "kaggle_preflight.ipynb"
FULL_NOTEBOOK_PATH = ROOT / "notebooks" / "kaggle_full.ipynb"
V2_CONFIG_PATH = ROOT / "configs" / "kaggle_full_v2.json"
V2_NOTEBOOK_PATH = ROOT / "notebooks" / "kaggle_full_v2.ipynb"
V2_REPORT_PATH = ROOT / "docs" / "kaggle_full_v2_static_report.json"
V3_CONFIG_PATH = ROOT / "configs" / "kaggle_full_v3.json"
V3_NOTEBOOK_PATH = ROOT / "notebooks" / "kaggle_full_v3.ipynb"
V3_REPORT_PATH = ROOT / "docs" / "kaggle_full_v3_static_report.json"
V4_CONFIG_PATH = ROOT / "configs" / "kaggle_full_v4.json"
V4_NOTEBOOK_PATH = ROOT / "notebooks" / "kaggle_full_v4.ipynb"
V4_REPORT_PATH = ROOT / "docs" / "kaggle_full_v4_static_report.json"
V5_CONFIG_PATH = ROOT / "configs" / "kaggle_full_v5.json"
V5_NOTEBOOK_PATH = ROOT / "notebooks" / "kaggle_full_v5.ipynb"
V5_REPORT_PATH = ROOT / "docs" / "kaggle_full_v5_static_report.json"
V6_CONFIG_PATH = ROOT / "configs" / "kaggle_full_v6.json"
V6_NOTEBOOK_PATH = ROOT / "notebooks" / "kaggle_full_v6.ipynb"
V6_REPORT_PATH = ROOT / "docs" / "kaggle_full_v6_static_report.json"
V7_CONFIG_PATH = ROOT / "configs" / "kaggle_full_v7.json"
V7_NOTEBOOK_PATH = ROOT / "notebooks" / "kaggle_full_v7.ipynb"
V7_REPORT_PATH = ROOT / "docs" / "kaggle_full_v7_static_report.json"
V8_CONFIG_PATH = ROOT / "configs" / "kaggle_full_v8.json"
V8_NOTEBOOK_PATH = ROOT / "notebooks" / "kaggle_full_v8.ipynb"
V8_REPORT_PATH = ROOT / "docs" / "kaggle_full_v8_static_report.json"
V9_R64_CONFIG_PATH = ROOT / "configs" / "kaggle_full_v9_r64.json"
V9_R64_NOTEBOOK_PATH = ROOT / "notebooks" / "kaggle_full_v9_r64.ipynb"
V9_R64_REPORT_PATH = ROOT / "docs" / "kaggle_full_v9_r64_static_report.json"
V9_LR_CONFIG_PATH = ROOT / "configs" / "kaggle_full_v9_lr2e4.json"
V9_LR_NOTEBOOK_PATH = ROOT / "notebooks" / "kaggle_full_v9_lr2e4.ipynb"
V9_LR_REPORT_PATH = ROOT / "docs" / "kaggle_full_v9_lr2e4_static_report.json"
V9_MASKED_R16_CONFIG_PATH = ROOT / "configs" / "kaggle_full_v9_masked_r16.json"
V9_MASKED_R16_NOTEBOOK_PATH = ROOT / "notebooks" / "kaggle_full_v9_masked_r16.ipynb"
V9_MASKED_R16_REPORT_PATH = ROOT / "docs" / "kaggle_full_v9_masked_r16_static_report.json"
V9_MASKED_R64_CONFIG_PATH = ROOT / "configs" / "kaggle_full_v9_masked_r64.json"
V9_MASKED_R64_NOTEBOOK_PATH = ROOT / "notebooks" / "kaggle_full_v9_masked_r64.ipynb"
V9_MASKED_R64_REPORT_PATH = ROOT / "docs" / "kaggle_full_v9_masked_r64_static_report.json"
V9_MASKED_LR_CONFIG_PATH = ROOT / "configs" / "kaggle_full_v9_masked_lr2e4.json"
V9_MASKED_LR_NOTEBOOK_PATH = ROOT / "notebooks" / "kaggle_full_v9_masked_lr2e4.ipynb"
V9_MASKED_LR_REPORT_PATH = ROOT / "docs" / "kaggle_full_v9_masked_lr2e4_static_report.json"
V9_4B_MASKED_R16_CONFIG_PATH = ROOT / "configs" / "kaggle_full_v9_4b_masked_r16.json"
V9_4B_MASKED_R16_NOTEBOOK_PATH = ROOT / "notebooks" / "kaggle_full_v9_4b_masked_r16.ipynb"
V9_4B_MASKED_R16_REPORT_PATH = ROOT / "docs" / "kaggle_full_v9_4b_masked_r16_static_report.json"
V9_4B_MASKED_R64_CONFIG_PATH = ROOT / "configs" / "kaggle_full_v9_4b_masked_r64.json"
V9_4B_MASKED_R64_NOTEBOOK_PATH = ROOT / "notebooks" / "kaggle_full_v9_4b_masked_r64.ipynb"
V9_4B_MASKED_R64_REPORT_PATH = ROOT / "docs" / "kaggle_full_v9_4b_masked_r64_static_report.json"
V9_4B_MASKED_LR_CONFIG_PATH = ROOT / "configs" / "kaggle_full_v9_4b_masked_lr2e4.json"
V9_4B_MASKED_LR_NOTEBOOK_PATH = ROOT / "notebooks" / "kaggle_full_v9_4b_masked_lr2e4.ipynb"
V9_4B_MASKED_LR_REPORT_PATH = ROOT / "docs" / "kaggle_full_v9_4b_masked_lr2e4_static_report.json"
V9_4B_MASKED_TIER4_CONFIG_PATH = ROOT / "configs" / "kaggle_full_v9_4b_masked_tier4.json"
V9_4B_MASKED_TIER4_NOTEBOOK_PATH = ROOT / "notebooks" / "kaggle_full_v9_4b_masked_tier4.ipynb"
V9_4B_MASKED_TIER4_REPORT_PATH = ROOT / "docs" / "kaggle_full_v9_4b_masked_tier4_static_report.json"
V9_4B_MASKED_TIER5_CONFIG_PATH = ROOT / "configs" / "kaggle_full_v9_4b_masked_tier5.json"
V9_4B_MASKED_TIER5_NOTEBOOK_PATH = ROOT / "notebooks" / "kaggle_full_v9_4b_masked_tier5.ipynb"
V9_4B_MASKED_TIER5_REPORT_PATH = ROOT / "docs" / "kaggle_full_v9_4b_masked_tier5_static_report.json"
V9_4B_MASKED_TIER6B_CONFIG_PATH = ROOT / "configs" / "kaggle_full_v9_4b_masked_tier6b.json"
V9_4B_MASKED_TIER6B_NOTEBOOK_PATH = ROOT / "notebooks" / "kaggle_full_v9_4b_masked_tier6b.ipynb"
V9_4B_MASKED_TIER6B_REPORT_PATH = ROOT / "docs" / "kaggle_full_v9_4b_masked_tier6b_static_report.json"
V9_4B_MASKED_TIER7B_CONFIG_PATH = ROOT / "configs" / "kaggle_full_v9_4b_masked_tier7b.json"
V9_4B_MASKED_TIER7B_NOTEBOOK_PATH = ROOT / "notebooks" / "kaggle_full_v9_4b_masked_tier7b.ipynb"
V9_4B_MASKED_TIER7B_REPORT_PATH = ROOT / "docs" / "kaggle_full_v9_4b_masked_tier7b_static_report.json"
V9_4B_MASKED_TIER8FINAL_CONFIG_PATH = ROOT / "configs" / "kaggle_full_v9_4b_masked_tier8final.json"
V9_4B_MASKED_TIER8FINAL_NOTEBOOK_PATH = ROOT / "notebooks" / "kaggle_full_v9_4b_masked_tier8final.ipynb"
V9_4B_MASKED_TIER8FINAL_REPORT_PATH = ROOT / "docs" / "kaggle_full_v9_4b_masked_tier8final_static_report.json"
V9_4B_MASKED_TIER8FINAL_PLUS_CONFIG_PATH = ROOT / "configs" / "kaggle_full_v9_4b_masked_tier8final_plus.json"
V9_4B_MASKED_TIER8FINAL_PLUS_NOTEBOOK_PATH = ROOT / "notebooks" / "kaggle_full_v9_4b_masked_tier8final_plus.ipynb"
V9_4B_MASKED_TIER8FINAL_PLUS_REPORT_PATH = ROOT / "docs" / "kaggle_full_v9_4b_masked_tier8final_plus_static_report.json"
V9_4B_PREFLIGHT_CONFIG_PATH = ROOT / "configs" / "kaggle_full_v9_4b_preflight.json"
V9_4B_PREFLIGHT_NOTEBOOK_PATH = ROOT / "notebooks" / "kaggle_full_v9_4b_preflight.ipynb"
V9_4B_PREFLIGHT_REPORT_PATH = ROOT / "docs" / "kaggle_full_v9_4b_preflight_static_report.json"
REPORT_PATH = ROOT / "docs" / "kaggle_preflight_static_report.json"
FULL_REPORT_PATH = ROOT / "docs" / "kaggle_full_static_report.json"

ALLOWED_CLI_FLAGS = frozenset({
    "-m",
    "--disable-pip-version-check",
    "--no-cache-dir",
    "--upgrade",
})
DEPRECATED_CLI_FLAGS = frozenset({"--use-deprecated"})

# Cell kinds are explicit markers so ordering is checked deterministically.
EXPECTED_CELL_KINDS = (
    "config", "environment", "runtime", "data_copy", "template",
    "model", "train", "result",
)

# Substrings the submitted source must contain for the operator checklist.
BASE_SOURCE_MARKERS = (
    "torch.cuda.get_device_name(0)",
    "torch.cuda.is_bf16_supported()",
    "FastLanguageModel.from_pretrained",
    "load_in_4bit=load_in_4bit",
    "FastLanguageModel.get_peft_model",
    "SFTTrainer(",
    "SFTConfig(",
    "trainer.train()",
    "torch.cuda.OutOfMemoryError",
    "math.isfinite",
    "model.save_pretrained",
    "RESULT_PATH.write_text",
    "raise RuntimeError",
    "template_path.read_text",
    "eos_token",
    "loss_is_decreasing",
    "oom_seen",
    "not oom_seen",
)

PROFILES = {
    "preflight": {
        "config": PREFLIGHT_CONFIG_PATH,
        "notebook": NOTEBOOK_PATH,
        "report": REPORT_PATH,
        "name": "kaggle_preflight",
        "max_steps": 20,
        "warmup_steps": 2,
        "markers": ("PREFLIGHT_STEPS == 20", "warmup_steps == 2"),
    },
    "full": {
        "config": FULL_CONFIG_PATH,
        "notebook": FULL_NOTEBOOK_PATH,
        "report": FULL_REPORT_PATH,
        "name": "kaggle_full",
        "max_steps": 2073,
        "warmup_steps": 50,
        "markers": (
            "MAX_STEPS == 2073", "warmup_steps == 50",
            "eval_dataset=eval_dataset", "load_best_model_at_end=load_best_model_at_end",
        ),
    },
    "v2": {
        "config": V2_CONFIG_PATH,
        "notebook": V2_NOTEBOOK_PATH,
        "report": V2_REPORT_PATH,
        "name": "kaggle_full_v2",
        "max_steps": 2157,
        "warmup_steps": 50,
        "markers": (
            "MAX_STEPS == 2157", "warmup_steps == 50",
            "eval_dataset=eval_dataset", "load_best_model_at_end=load_best_model_at_end",
        ),
    },
    "v3": {
        "config": V3_CONFIG_PATH,
        "notebook": V3_NOTEBOOK_PATH,
        "report": V3_REPORT_PATH,
        "name": "kaggle_full_v3",
        "max_steps": 1750,
        "warmup_steps": 50,
        "markers": (
            "MAX_STEPS == 1750", "warmup_steps == 50",
            "eval_dataset=eval_dataset", "load_best_model_at_end=load_best_model_at_end",
        ),
    },
    "v4": {
        "config": V4_CONFIG_PATH,
        "notebook": V4_NOTEBOOK_PATH,
        "report": V4_REPORT_PATH,
        "name": "kaggle_full_v4",
        "max_steps": 1838,
        "warmup_steps": 50,
        "markers": (
            "MAX_STEPS == 1838", "warmup_steps == 50",
            "eval_dataset=eval_dataset", "load_best_model_at_end=load_best_model_at_end",
        ),
    },
    "v5": {
        "config": V5_CONFIG_PATH,
        "notebook": V5_NOTEBOOK_PATH,
        "report": V5_REPORT_PATH,
        "name": "kaggle_full_v5",
        "max_steps": 1526,
        "warmup_steps": 50,
        "markers": (
            "MAX_STEPS == 1526", "warmup_steps == 50",
            "eval_dataset=eval_dataset", "load_best_model_at_end=load_best_model_at_end",
        ),
    },
    "v6": {
        "config": V6_CONFIG_PATH,
        "notebook": V6_NOTEBOOK_PATH,
        "report": V6_REPORT_PATH,
        "name": "kaggle_full_v6",
        "max_steps": 1538,
        "warmup_steps": 50,
        "markers": (
            "MAX_STEPS == 1538", "warmup_steps == 50",
            "eval_dataset=eval_dataset", "load_best_model_at_end=load_best_model_at_end",
            "generation_gate_checkpoint_selected", "saved_checkpoints",
        ),
    },
    "v7": {
        "config": V7_CONFIG_PATH,
        "notebook": V7_NOTEBOOK_PATH,
        "report": V7_REPORT_PATH,
        "name": "kaggle_full_v7",
        "max_steps": 1600,
        "warmup_steps": 50,
        "markers": (
            "MAX_STEPS == 1600", "warmup_steps == 50",
            "eval_dataset=eval_dataset", "load_best_model_at_end=load_best_model_at_end",
            "generation_gate_checkpoint_selected", "saved_checkpoints",
        ),
    },
    "v8": {
        "config": V8_CONFIG_PATH,
        "notebook": V8_NOTEBOOK_PATH,
        "report": V8_REPORT_PATH,
        "name": "kaggle_full_v8",
        "max_steps": 1638,
        "warmup_steps": 50,
        "markers": (
            "MAX_STEPS == 1638", "warmup_steps == 50",
            "eval_dataset=eval_dataset", "load_best_model_at_end=load_best_model_at_end",
            "generation_gate_checkpoint_selected", "saved_checkpoints",
        ),
    },
    "v9_r64": {
        "config": V9_R64_CONFIG_PATH,
        "notebook": V9_R64_NOTEBOOK_PATH,
        "report": V9_R64_REPORT_PATH,
        "name": "kaggle_full_v9_r64",
        "max_steps": 1638,
        "warmup_steps": 50,
        "markers": (
            "MAX_STEPS == 1638", "warmup_steps == 50",
            "eval_dataset=eval_dataset", "load_best_model_at_end=load_best_model_at_end",
            "generation_gate_checkpoint_selected", "saved_checkpoints",
        ),
    },
    "v9_lr2e4": {
        "config": V9_LR_CONFIG_PATH,
        "notebook": V9_LR_NOTEBOOK_PATH,
        "report": V9_LR_REPORT_PATH,
        "name": "kaggle_full_v9_lr2e4",
        "max_steps": 1638,
        "warmup_steps": 50,
        "markers": (
            "MAX_STEPS == 1638", "warmup_steps == 50",
            "eval_dataset=eval_dataset", "load_best_model_at_end=load_best_model_at_end",
            "generation_gate_checkpoint_selected", "saved_checkpoints",
        ),
    },
    "v9_masked_r16": {
        "config": V9_MASKED_R16_CONFIG_PATH,
        "notebook": V9_MASKED_R16_NOTEBOOK_PATH,
        "report": V9_MASKED_R16_REPORT_PATH,
        "name": "kaggle_full_v9_masked_r16",
        "max_steps": 1750,
        "warmup_steps": 50,
        "markers": (
            "MAX_STEPS == 1750", "warmup_steps == 50",
            "eval_dataset=eval_dataset", "load_best_model_at_end=load_best_model_at_end",
            "generation_gate_checkpoint_selected", "saved_checkpoints",
            "completion_only_loss=True", "assistant_only_loss=False",
            "expand_rendered_texts", "len(train_examples) == 14000",
        ),
    },
    "v9_masked_r64": {
        "config": V9_MASKED_R64_CONFIG_PATH,
        "notebook": V9_MASKED_R64_NOTEBOOK_PATH,
        "report": V9_MASKED_R64_REPORT_PATH,
        "name": "kaggle_full_v9_masked_r64",
        "max_steps": 1750,
        "warmup_steps": 50,
        "markers": (
            "MAX_STEPS == 1750", "warmup_steps == 50",
            "eval_dataset=eval_dataset", "load_best_model_at_end=load_best_model_at_end",
            "generation_gate_checkpoint_selected", "saved_checkpoints",
            "completion_only_loss=True", "assistant_only_loss=False",
            "expand_rendered_texts", "len(train_examples) == 14000",
        ),
    },
    "v9_masked_lr2e4": {
        "config": V9_MASKED_LR_CONFIG_PATH,
        "notebook": V9_MASKED_LR_NOTEBOOK_PATH,
        "report": V9_MASKED_LR_REPORT_PATH,
        "name": "kaggle_full_v9_masked_lr2e4",
        "max_steps": 1750,
        "warmup_steps": 50,
        "markers": (
            "MAX_STEPS == 1750", "warmup_steps == 50",
            "eval_dataset=eval_dataset", "load_best_model_at_end=load_best_model_at_end",
            "generation_gate_checkpoint_selected", "saved_checkpoints",
            "completion_only_loss=True", "assistant_only_loss=False",
            "expand_rendered_texts", "len(train_examples) == 14000",
        ),
    },
    "v9_4b_masked_r16": {
        "config": V9_4B_MASKED_R16_CONFIG_PATH,
        "notebook": V9_4B_MASKED_R16_NOTEBOOK_PATH,
        "report": V9_4B_MASKED_R16_REPORT_PATH,
        "name": "kaggle_full_v9_4b_masked_r16",
        "max_steps": 1750,
        "warmup_steps": 50,
        "markers": (
            "MAX_STEPS == 1750", "warmup_steps == 50",
            "eval_dataset=eval_dataset", "load_best_model_at_end=load_best_model_at_end",
            "generation_gate_checkpoint_selected", "saved_checkpoints",
            "completion_only_loss=True", "assistant_only_loss=False",
            "expand_rendered_texts", "len(train_examples) == 14000",
        ),
    },
    "v9_4b_masked_r64": {
        "config": V9_4B_MASKED_R64_CONFIG_PATH,
        "notebook": V9_4B_MASKED_R64_NOTEBOOK_PATH,
        "report": V9_4B_MASKED_R64_REPORT_PATH,
        "name": "kaggle_full_v9_4b_masked_r64",
        "max_steps": 1750,
        "warmup_steps": 50,
        "markers": (
            "MAX_STEPS == 1750", "warmup_steps == 50",
            "eval_dataset=eval_dataset", "load_best_model_at_end=load_best_model_at_end",
            "generation_gate_checkpoint_selected", "saved_checkpoints",
            "completion_only_loss=True", "assistant_only_loss=False",
            "expand_rendered_texts", "len(train_examples) == 14000",
        ),
    },
    "v9_4b_masked_lr2e4": {
        "config": V9_4B_MASKED_LR_CONFIG_PATH,
        "notebook": V9_4B_MASKED_LR_NOTEBOOK_PATH,
        "report": V9_4B_MASKED_LR_REPORT_PATH,
        "name": "kaggle_full_v9_4b_masked_lr2e4",
        "max_steps": 1750,
        "warmup_steps": 50,
        "markers": (
            "MAX_STEPS == 1750", "warmup_steps == 50",
            "eval_dataset=eval_dataset", "load_best_model_at_end=load_best_model_at_end",
            "generation_gate_checkpoint_selected", "saved_checkpoints",
            "completion_only_loss=True", "assistant_only_loss=False",
            "expand_rendered_texts", "len(train_examples) == 14000",
        ),
    },
    "v9_4b_masked_tier5": {
        "config": V9_4B_MASKED_TIER5_CONFIG_PATH,
        "notebook": V9_4B_MASKED_TIER5_NOTEBOOK_PATH,
        "report": V9_4B_MASKED_TIER5_REPORT_PATH,
        "name": "kaggle_full_v9_4b_masked_tier5",
        "max_steps": 2086,
        "warmup_steps": 50,
        "markers": (
            "MAX_STEPS == 2086", "warmup_steps == 50",
            "eval_dataset=eval_dataset", "load_best_model_at_end=load_best_model_at_end",
            "generation_gate_checkpoint_selected", "saved_checkpoints",
            "completion_only_loss=True", "assistant_only_loss=False",
            "expand_rendered_texts", "len(train_examples) == 16677",
        ),
    },
    "v9_4b_masked_tier6b": {
        "config": V9_4B_MASKED_TIER6B_CONFIG_PATH,
        "notebook": V9_4B_MASKED_TIER6B_NOTEBOOK_PATH,
        "report": V9_4B_MASKED_TIER6B_REPORT_PATH,
        "name": "kaggle_full_v9_4b_masked_tier6b",
        "max_steps": 2158,
        "warmup_steps": 50,
        "markers": (
            "MAX_STEPS == 2158", "warmup_steps == 50",
            "eval_dataset=eval_dataset", "load_best_model_at_end=load_best_model_at_end",
            "generation_gate_checkpoint_selected", "saved_checkpoints",
            "completion_only_loss=True", "assistant_only_loss=False",
            "expand_rendered_texts", "len(train_examples) == 17260",
        ),
    },
    "v9_4b_masked_tier7b": {
        "config": V9_4B_MASKED_TIER7B_CONFIG_PATH,
        "notebook": V9_4B_MASKED_TIER7B_NOTEBOOK_PATH,
        "report": V9_4B_MASKED_TIER7B_REPORT_PATH,
        "name": "kaggle_full_v9_4b_masked_tier7b",
        "max_steps": 2202,
        "warmup_steps": 50,
        "markers": (
            "MAX_STEPS == 2202", "warmup_steps == 50",
            "eval_dataset=eval_dataset", "load_best_model_at_end=load_best_model_at_end",
            "generation_gate_checkpoint_selected", "saved_checkpoints",
            "completion_only_loss=True", "assistant_only_loss=False",
            "expand_rendered_texts", "len(train_examples) == 17604",
        ),
    },
    "v9_4b_masked_tier8final": {
        "config": V9_4B_MASKED_TIER8FINAL_CONFIG_PATH,
        "notebook": V9_4B_MASKED_TIER8FINAL_NOTEBOOK_PATH,
        "report": V9_4B_MASKED_TIER8FINAL_REPORT_PATH,
        "name": "kaggle_full_v9_4b_masked_tier8final",
        "max_steps": 2414,
        "warmup_steps": 50,
        "markers": (
            "MAX_STEPS == 2414", "warmup_steps == 50",
            "eval_dataset=eval_dataset", "load_best_model_at_end=load_best_model_at_end",
            "generation_gate_checkpoint_selected", "saved_checkpoints",
            "completion_only_loss=True", "assistant_only_loss=False",
            "expand_rendered_texts", "len(train_examples) == 19312",
        ),
    },
    "v9_4b_masked_tier8final_plus": {
        "config": V9_4B_MASKED_TIER8FINAL_PLUS_CONFIG_PATH,
        "notebook": V9_4B_MASKED_TIER8FINAL_PLUS_NOTEBOOK_PATH,
        "report": V9_4B_MASKED_TIER8FINAL_PLUS_REPORT_PATH,
        "name": "kaggle_full_v9_4b_masked_tier8final_plus",
        "max_steps": 2420,
        "warmup_steps": 50,
        "markers": (
            "MAX_STEPS == 2420", "warmup_steps == 50",
            "eval_dataset=eval_dataset", "load_best_model_at_end=load_best_model_at_end",
            "generation_gate_checkpoint_selected", "saved_checkpoints",
            "completion_only_loss=True", "assistant_only_loss=False",
            "expand_rendered_texts", "len(train_examples) == 19348",
        ),
    },
    "v9_4b_masked_tier8final_pp": {
        "config": ROOT / "configs" / "kaggle_full_v9_4b_masked_tier8final_pp.json",
        "notebook": ROOT / "notebooks" / "kaggle_full_v9_4b_masked_tier8final_pp.ipynb",
        "report": ROOT / "docs" / "kaggle_full_v9_4b_masked_tier8final_pp_static_report.json",
        "name": "kaggle_full_v9_4b_masked_tier8final_pp",
        "max_steps": 2544,
        "warmup_steps": 50,
        "markers": (
            "MAX_STEPS == 2544", "warmup_steps == 50",
            "eval_dataset=eval_dataset", "load_best_model_at_end=load_best_model_at_end",
            "generation_gate_checkpoint_selected", "saved_checkpoints",
            "completion_only_loss=True", "assistant_only_loss=False",
            "expand_rendered_texts", "len(train_examples) == 20345",
        ),
    },
    "v9_4b_masked_tier4": {
        "config": V9_4B_MASKED_TIER4_CONFIG_PATH,
        "notebook": V9_4B_MASKED_TIER4_NOTEBOOK_PATH,
        "report": V9_4B_MASKED_TIER4_REPORT_PATH,
        "name": "kaggle_full_v9_4b_masked_tier4",
        "max_steps": 2074,
        "warmup_steps": 50,
        "markers": (
            "MAX_STEPS == 2074", "warmup_steps == 50",
            "eval_dataset=eval_dataset", "load_best_model_at_end=load_best_model_at_end",
            "generation_gate_checkpoint_selected", "saved_checkpoints",
            "completion_only_loss=True", "assistant_only_loss=False",
            "expand_rendered_texts", "len(train_examples) == 16583",
        ),
    },
    "v9_4b_preflight": {
        "config": V9_4B_PREFLIGHT_CONFIG_PATH,
        "notebook": V9_4B_PREFLIGHT_NOTEBOOK_PATH,
        "report": V9_4B_PREFLIGHT_REPORT_PATH,
        "name": "kaggle_full_v9_4b_preflight",
        "max_steps": 25,
        "warmup_steps": 5,
        "markers": (
            "MAX_STEPS == 25", "warmup_steps == 5",
            "eval_dataset=eval_dataset", "load_best_model_at_end=load_best_model_at_end",
            "generation_gate_checkpoint_selected", "saved_checkpoints",
            "completion_only_loss=True", "assistant_only_loss=False",
            "expand_rendered_texts", "len(train_examples) == 14000",
            "elapsed_seconds", "torch.cuda.max_memory_allocated",
            "steps_per_sec",
        ),
    },
}

FLAG_RE = re.compile(r"(?<![\w/])(--[A-Za-z][A-Za-z0-9-]*|-[A-Za-z])(?![A-Za-z0-9])")
PATH_RE = re.compile(
    r"(?<![\w./-])((?:configs|scripts|data|docs|notebooks)/[A-Za-z0-9_][A-Za-z0-9_./-]*)"
)
CELL_KIND_RE = re.compile(r"(?m)^\s*#\s*CELL_KIND:\s*([a-z_]+)\s*$")
CONFIG_VAR_NAMES = frozenset({"cfg", "config"})
PINNED_TRUNCATION_KEYS = (
    "truncation", "truncation_side", "max_seq_length_hard_ceiling_multiplier",
)
PARITY_EXCEPTIONS = frozenset({"name", "max_steps", "warmup_steps"})
PREFLIGHT_WARMUP_STEPS = 2
FULL_WARMUP_STEPS = 50

# Full-run recipe pins checked in addition to scripts/kaggle_run.self_check().
FULL_RECIPE_PINS = {
    "per_device_train_batch_size": 2,
    "gradient_accumulation_steps": 8,
    "num_gpus": 1,
    "epochs": 3,
    "effective_batch_size": 16,
    "save_steps": 50,
    "eval_steps": 50,
    "save_total_limit": 5,
    "eval_strategy": "steps",
    "checkpoint_selection_metric": "eval_loss",
    "checkpoint_selection_mode": "min",
    "metric_for_best_model": "eval_loss",
    "greater_is_better": False,
    "load_best_model_at_end": True,
    "ranked_checkpoint_evaluation": True,
    "dtype": "bfloat16",
    "trainer": "unsloth",
}

# v3 changes the recipe: 2 epochs, LR 5e-5, dropout 0.05, cadence 175.
V3_RECIPE_PINS = {
    **FULL_RECIPE_PINS,
    "epochs": 2,
    "save_steps": 175,
    "eval_steps": 175,
}
V4_RECIPE_PINS = dict(V3_RECIPE_PINS)
V5_RECIPE_PINS = dict(V3_RECIPE_PINS)
# v6 keeps all checkpoints for local generation-gate selection instead of
# loading the best one by eval_loss.
V6_RECIPE_PINS = {**V5_RECIPE_PINS, "load_best_model_at_end": False}
V7_RECIPE_PINS = dict(V6_RECIPE_PINS)
V8_RECIPE_PINS = {**V7_RECIPE_PINS, "save_steps": 200, "eval_steps": 200}
V9_R64_RECIPE_PINS = {**V8_RECIPE_PINS, "lora_rank": 64}
V9_LR_RECIPE_PINS = {**V8_RECIPE_PINS, "learning_rate": 2e-4}
# Masked arms: v8 recipe + masked-loss expansion (14,000 examples -> 1750
# steps, checked via profile max_steps). The r64 arm deliberately keeps
# lora_alpha=32 unscaled for one-change comparability (see
# scripts/build_full_notebook_v9_masked.py).
V9_MASKED_R16_RECIPE_PINS = dict(V8_RECIPE_PINS)
V9_MASKED_R64_RECIPE_PINS = {**V8_RECIPE_PINS, "lora_rank": 64}
V9_MASKED_LR_RECIPE_PINS = {**V8_RECIPE_PINS, "learning_rate": 2e-4}
# 4B masked arms: mirror the v9 masked pins exactly (same recipe, 4B base).
V9_4B_MASKED_R16_RECIPE_PINS = dict(V8_RECIPE_PINS)
V9_4B_MASKED_R64_RECIPE_PINS = {**V8_RECIPE_PINS, "lora_rank": 64}
V9_4B_MASKED_LR_RECIPE_PINS = {**V8_RECIPE_PINS, "learning_rate": 2e-4}
V9_4B_PREFLIGHT_RECIPE_PINS = dict(V9_4B_MASKED_R16_RECIPE_PINS)
V9_4B_MASKED_TIER4_RECIPE_PINS = dict(V9_4B_MASKED_R16_RECIPE_PINS)
V9_4B_MASKED_TIER5_RECIPE_PINS = dict(V9_4B_MASKED_TIER4_RECIPE_PINS)


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _resolve(path: str | Path) -> Path:
    candidate = Path(path)
    if candidate.is_absolute():
        return candidate
    if candidate.exists():
        return candidate.resolve()
    return (ROOT / candidate).resolve()


def _cell_source(cell: dict) -> str:
    source = cell.get("source", "")
    if isinstance(source, list):
        return "".join(source)
    return str(source)


def _string_constants(tree: ast.AST) -> list[str]:
    return [
        node.value for node in ast.walk(tree)
        if isinstance(node, ast.Constant) and isinstance(node.value, str)
    ]


def _config_keys(tree: ast.AST) -> set[str]:
    """Collect cfg['key'] / config['key'] reads from parsed source (AST-based)."""
    keys: set[str] = set()
    for node in ast.walk(tree):
        if (isinstance(node, ast.Subscript)
                and isinstance(node.value, ast.Name)
                and node.value.id in CONFIG_VAR_NAMES
                and isinstance(node.slice, ast.Constant)
                and isinstance(node.slice.value, str)):
            keys.add(node.slice.value)
    return keys


def template_digest_error(cfg: dict, base: Path = ROOT) -> str | None:
    """Fail closed on Qwen3.5 template drift, using the assembler's pinned hash."""
    from scripts.assemble import TEMPLATE_SHA256  # primary source, not re-typed

    rel = cfg.get("chat_template_file")
    if not isinstance(rel, str) or not rel:
        return "chat_template_file missing from preflight config"
    path = base / rel
    if not path.is_file():
        return f"pinned chat template missing: {rel}"
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != TEMPLATE_SHA256:
        return (
            f"pinned Qwen3.5 chat template SHA-256 drift: {digest} "
            f"!= {TEMPLATE_SHA256}"
        )
    return None


def _config_parity(cfg: dict, full: dict, smoke: dict, profile: str) -> tuple[dict, list[str]]:
    """Check the profile's config against the pinned full recipe; return summary."""
    profile_cfg = PROFILES[profile]
    errors: list[str] = []

    if profile == "preflight":
        # Preflight must equal the pinned full config except name/steps/warmup.
        expected = dict(full)
        expected["name"] = "kaggle_preflight"
        expected["max_steps"] = 20
        expected["warmup_steps"] = PREFLIGHT_WARMUP_STEPS
        for key in sorted(set(expected) | set(cfg)):
            if key in PARITY_EXCEPTIONS:
                continue
            if expected.get(key) != cfg.get(key):
                errors.append(
                    f"config parity drift: {key}={cfg.get(key)!r} "
                    f"!= {expected.get(key)!r}"
                )
    else:
        # Full profile: the config IS the canonical spec, so check the recipe
        # pins directly (not against itself).
        recipe_pins = {
            "v9_masked_r16": V9_MASKED_R16_RECIPE_PINS,
            "v9_masked_r64": V9_MASKED_R64_RECIPE_PINS,
            "v9_masked_lr2e4": V9_MASKED_LR_RECIPE_PINS,
            "v9_4b_masked_r16": V9_4B_MASKED_R16_RECIPE_PINS,
            "v9_4b_masked_r64": V9_4B_MASKED_R64_RECIPE_PINS,
            "v9_4b_masked_lr2e4": V9_4B_MASKED_LR_RECIPE_PINS,
            "v9_4b_masked_tier5": V9_4B_MASKED_TIER5_RECIPE_PINS,
            "v9_4b_masked_tier6b": V9_4B_MASKED_TIER5_RECIPE_PINS,
            "v9_4b_masked_tier7b": V9_4B_MASKED_TIER5_RECIPE_PINS,
            "v9_4b_masked_tier8final": V9_4B_MASKED_TIER5_RECIPE_PINS,
            "v9_4b_masked_tier8final_plus": V9_4B_MASKED_TIER5_RECIPE_PINS,
            "v9_4b_masked_tier8final_pp": V9_4B_MASKED_TIER5_RECIPE_PINS,
            "v9_4b_masked_tier4": V9_4B_MASKED_TIER4_RECIPE_PINS,
            "v9_4b_preflight": V9_4B_PREFLIGHT_RECIPE_PINS,
            "v9_r64": V9_R64_RECIPE_PINS,
            "v9_lr2e4": V9_LR_RECIPE_PINS,
            "v8": V8_RECIPE_PINS,
            "v7": V7_RECIPE_PINS,
            "v6": V6_RECIPE_PINS,
            "v5": V5_RECIPE_PINS,
            "v4": V4_RECIPE_PINS,
            "v3": V3_RECIPE_PINS,
        }
        pins = recipe_pins.get(profile, FULL_RECIPE_PINS)
        for key, value in sorted(pins.items()):
            if cfg.get(key) != value:
                errors.append(
                    f"full-run recipe drift: {key}={cfg.get(key)!r} != {value!r}"
                )

    if cfg.get("name") != profile_cfg["name"]:
        errors.append(f"{profile} name must be {profile_cfg['name']!r}")
    if cfg.get("max_steps") != profile_cfg["max_steps"]:
        errors.append(f"{profile} max_steps must be {profile_cfg['max_steps']}")
    if cfg.get("warmup_steps") != profile_cfg["warmup_steps"]:
        errors.append(
            f"{profile} warmup_steps must be {profile_cfg['warmup_steps']}"
        )
    for key in PINNED_TRUNCATION_KEYS:
        if cfg.get(key) != smoke.get(key):
            errors.append(f"truncation pin drift: {key} differs from smoke config")
    if cfg.get("load_in_4bit") is not False or cfg.get("load_in_8bit") is not False:
        errors.append("QLoRA is forbidden: load_in_4bit/load_in_8bit must be false")
    if cfg.get("fail_on_any_error") is not True:
        errors.append("fail_on_any_error must be true")
    if profile == "v2":
        expected_train, expected_eval = "data/final_v2/train.jsonl", "data/final_v2/eval.jsonl"
    elif profile == "v3":
        expected_train, expected_eval = "data/final_v3/train.jsonl", "data/final_v3/eval.jsonl"
    elif profile == "v4":
        expected_train, expected_eval = "data/final_v4/train.jsonl", "data/final_v4/eval.jsonl"
    elif profile == "v5":
        expected_train, expected_eval = "data/final_v5/train.jsonl", "data/final_v5/eval.jsonl"
    elif profile == "v6":
        expected_train, expected_eval = "data/final_v6/train.jsonl", "data/final_v6/eval.jsonl"
    elif profile == "v7":
        expected_train, expected_eval = "data/final_v7/train.jsonl", "data/final_v7/eval.jsonl"
    elif profile == "v9_4b_masked_tier5":
        expected_train, expected_eval = "data/final_tier5/train.jsonl", "data/final_tier5/eval.jsonl"
    elif profile == "v9_4b_masked_tier6b":
        expected_train, expected_eval = "data/final_tier6b/train.jsonl", "data/final_tier6b/eval.jsonl"
    elif profile == "v9_4b_masked_tier7b":
        expected_train, expected_eval = "data/final_tier7b/train.jsonl", "data/final_tier7b/eval.jsonl"
    elif profile == "v9_4b_masked_tier8final":
        expected_train, expected_eval = "data/final_tier8final/train.jsonl", "data/final_tier8final/eval.jsonl"
    elif profile == "v9_4b_masked_tier8final_plus":
        expected_train, expected_eval = "data/final_tier8final_plus/train.jsonl", "data/final_tier8final_plus/eval.jsonl"
    elif profile == "v9_4b_masked_tier8final_pp":
        expected_train, expected_eval = "data/final_tier8final_pp/train.jsonl", "data/final_tier8final_pp/eval.jsonl"
    elif profile == "v9_4b_masked_tier4":
        expected_train, expected_eval = "data/final_tier4/train.jsonl", "data/final_tier4/eval.jsonl"
    elif profile in ("v8", "v9_r64", "v9_lr2e4", "v9_masked_r16",
                     "v9_masked_r64", "v9_masked_lr2e4",
                     "v9_4b_masked_r16", "v9_4b_masked_r64",
                     "v9_4b_masked_lr2e4", "v9_4b_preflight"):
        expected_train, expected_eval = "data/final_v8/train.jsonl", "data/final_v8/eval.jsonl"
    else:
        expected_train, expected_eval = "data/final/train.jsonl", "data/final/eval.jsonl"
    if cfg.get("dataset") != expected_train:
        errors.append(f"dataset must be {expected_train}")
    if (cfg.get("eval_dataset") != expected_eval
            or cfg.get("eval_dataset") == cfg.get("dataset")):
        errors.append("held-out eval must stay separate from train")

    listed = cfg.get("required_translation_keys")
    if not isinstance(listed, list) or len(listed) != 31 or len(set(listed)) != 31:
        errors.append("required_translation_keys must list 31 unique custom keys")
    if set(listed or ()) != set(full.get("required_translation_keys") or ()):
        errors.append("required_translation_keys must match kaggle_full.json exactly")
    if set(listed or ()) - set(cfg):
        errors.append("required_translation_keys references keys absent from config")

    summary = {
        "max_steps": cfg.get("max_steps"),
        "name": cfg.get("name"),
        "dataset": cfg.get("dataset"),
        "chat_template_file": cfg.get("chat_template_file"),
        "eos_token": cfg.get("eos_token"),
        "warmup_steps": cfg.get("warmup_steps"),
        "translation_keys": len(listed) if isinstance(listed, list) else None,
        "full_recipe": {
            "warmup_steps": full.get("warmup_steps"),
            "per_device_train_batch_size": full.get("per_device_train_batch_size"),
            "gradient_accumulation_steps": full.get("gradient_accumulation_steps"),
            "num_gpus": full.get("num_gpus"),
            "epochs": full.get("epochs"),
            "max_steps": full.get("max_steps"),
            "effective_batch_size": full.get("effective_batch_size"),
        },
    }
    return summary, errors


def validate_notebook_source(path: str | Path | None = None,
                             report_path: str | Path | None = None,
                             profile: str = "preflight") -> dict:
    """Validate the exact notebook at ``path`` and return a pass/fail report.

    The canonical report is written only when validating the default notebook
    for ``profile``, or when ``report_path`` is explicitly supplied. Throwaway
    copies passed via ``path`` never overwrite the canonical report.
    """
    if profile not in PROFILES:
        raise ValueError(f"unknown validation profile: {profile!r}")
    profile_cfg = PROFILES[profile]
    notebook_path = _resolve(path if path is not None else profile_cfg["notebook"])
    errors: list[str] = []
    code_cells = 0
    cell_kinds: dict[str, int] = {}
    flags_found: set[str] = set()
    referenced_paths: set[str] = set()
    consumed_keys: set[str] = set()
    notebook_sha256 = ""
    config_summary: dict = {}
    template_digest: str | None = None
    template_error: str | None = None

    if not notebook_path.is_file():
        errors.append(f"notebook missing: {notebook_path}")
    else:
        raw = notebook_path.read_bytes()
        notebook_sha256 = hashlib.sha256(raw).hexdigest()
        try:
            notebook = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            errors.append(f"notebook is not valid UTF-8 JSON: {exc}")
            notebook = None

        if notebook is not None:
            if notebook.get("nbformat") != 4:
                errors.append("notebook nbformat must be 4")
            cells = notebook.get("cells")
            if not isinstance(cells, list):
                errors.append("notebook has no cells list")
                cells = []

            all_sources: list[str] = []
            for index, cell in enumerate(cells, start=1):
                if cell.get("cell_type") != "code":
                    continue
                code_cells += 1
                source = _cell_source(cell)
                all_sources.append(source)

                try:
                    tree = ast.parse(source, filename=f"cell-{index}")
                except SyntaxError as exc:
                    errors.append(
                        f"cell {index} fails ast.parse: {exc.msg} "
                        f"(line {exc.lineno}, col {exc.offset})"
                    )
                    continue

                kinds = CELL_KIND_RE.findall(source)
                if len(kinds) != 1:
                    errors.append(
                        f"cell {index} must carry exactly one # CELL_KIND marker "
                        f"(found {kinds})"
                    )
                else:
                    kind = kinds[0]
                    if kind in cell_kinds:
                        errors.append(f"duplicate CELL_KIND {kind!r} at cell {index}")
                    cell_kinds[kind] = index

                consumed_keys.update(_config_keys(tree))
                for value in _string_constants(tree):
                    flags_found.update(FLAG_RE.findall(value))
                    referenced_paths.update(PATH_RE.findall(value))

            source = "\n".join(all_sources)
            for flag in sorted(flags_found):
                if flag in DEPRECATED_CLI_FLAGS:
                    errors.append(f"deprecated CLI flag in notebook source: {flag}")
                elif flag not in ALLOWED_CLI_FLAGS:
                    errors.append(f"CLI flag not on pinned allowlist: {flag}")

            # Cell ordering: setup, then data copy, then training, then result.
            for kind in EXPECTED_CELL_KINDS:
                if kind not in cell_kinds:
                    errors.append(f"missing required CELL_KIND: {kind}")
            found = [cell_kinds[k] for k in EXPECTED_CELL_KINDS if k in cell_kinds]
            if found != sorted(found):
                errors.append(f"cell ordering drift: {cell_kinds}")
            if "data_copy" in cell_kinds and "train" in cell_kinds:
                if cell_kinds["data_copy"] >= cell_kinds["train"]:
                    errors.append("data-copy cells must precede training cells")

            markers = tuple(BASE_SOURCE_MARKERS) + tuple(profile_cfg["markers"])
            for marker in markers:
                if marker not in source:
                    errors.append(f"required source marker missing: {marker!r}")

    # Config parity is checked even when the notebook itself is broken, so the
    # report always says something useful about the submitted artifacts.
    try:
        cfg = _load_json(profile_cfg["config"])
        full = _load_json(FULL_CONFIG_PATH)
        smoke = _load_json(SMOKE_CONFIG_PATH)
        config_summary, parity_errors = _config_parity(cfg, full, smoke, profile)
        errors.extend(parity_errors)

        # Paths pinned by config values are local references too.
        for key in ("dataset", "eval_dataset", "chat_template_file"):
            value = cfg.get(key)
            if isinstance(value, str) and value:
                referenced_paths.add(value)

        # Local byte-pin check: template drift must fail before a queue is spent.
        template_error = template_digest_error(cfg)
        if template_error is not None:
            errors.append(template_error)
            template_digest = "MISMATCH"
        else:
            from scripts.assemble import TEMPLATE_SHA256
            template_digest = TEMPLATE_SHA256

        try:
            from scripts.kaggle_run import self_check
            if self_check(full) is not True:
                errors.append("kaggle_full.json failed its own self_check")
        except Exception as exc:  # fail closed on any self-check problem
            errors.append(f"kaggle_full.json self_check raised: {exc}")

        # Every custom key must actually be consumed by the notebook source.
        for key in full.get("required_translation_keys", []):
            if key not in consumed_keys:
                errors.append(f"notebook does not consume config key: {key}")
        if "max_steps" not in consumed_keys:
            errors.append("notebook does not consume cfg['max_steps']")
    except Exception as exc:  # unreadable config is a hard failure
        errors.append(f"config parity check failed: {exc}")

    for rel in sorted(referenced_paths):
        if ".." in Path(rel).parts:
            errors.append(f"referenced path escapes workspace: {rel}")
        elif not (ROOT / rel).is_file():
            errors.append(f"referenced local path does not exist: {rel}")

    # Local mirror of the notebook INPUT_ROOT: a missing attached input must be
    # caught here, not after a Kaggle queue.
    layout = check_layout(profile)
    if not layout["ok"]:
        errors.append("local input layout missing: " + ", ".join(layout["missing"]))

    if report_path is not None:
        destination = _resolve(report_path)
    elif notebook_path == _resolve(profile_cfg["notebook"]):
        destination = profile_cfg["report"]
    else:
        destination = None

    report = {
        "ok": not errors,
        "profile": profile,
        "notebook": notebook_path.relative_to(ROOT).as_posix()
        if notebook_path.is_relative_to(ROOT) else str(notebook_path),
        "notebook_sha256": notebook_sha256,
        "code_cells": code_cells,
        "cell_kinds": cell_kinds,
        "flags_found": sorted(flags_found),
        "allowed_cli_flags": sorted(ALLOWED_CLI_FLAGS),
        "referenced_paths": sorted(referenced_paths),
        "consumed_config_keys": sorted(consumed_keys),
        "config": config_summary,
        "template_sha256": template_digest,
        "template_sha256_ok": template_error is None,
        "input_layout": layout,
        "report_written": destination is not None,
        "errors": errors,
    }

    if destination is not None:
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
            newline="\n",
        )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=sorted(PROFILES), default="preflight",
                        help="which notebook and config to validate")
    parser.add_argument("--path", type=Path, default=None,
                        help="notebook to statically validate "
                             "(default: profile's notebook)")
    parser.add_argument("--report", type=Path, default=None,
                        help="explicit report destination (default: canonical "
                             "report only for the profile's default notebook)")
    args = parser.parse_args()
    profile_cfg = PROFILES[args.profile]
    path = args.path if args.path is not None else profile_cfg["notebook"]
    report = validate_notebook_source(path, report_path=args.report,
                                      profile=args.profile)
    destination = args.report if args.report is not None else (
        profile_cfg["report"] if report["report_written"] else "none (copy validation)"
    )
    if report["ok"]:
        print(f"STATIC VALIDATION OK [{args.profile}]: {report['notebook']} "
              f"(sha256={report['notebook_sha256'][:12]}, "
              f"cells={report['code_cells']}, report={destination})")
    else:
        print(f"STATIC VALIDATION FAILED [{args.profile}] "
              f"({len(report['errors'])} errors):", file=sys.stderr)
        for error in report["errors"]:
            print("  - " + error, file=sys.stderr)
        print(f"report: {destination}", file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
