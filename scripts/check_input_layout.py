"""Local check of the file layout a Kaggle notebook expects under INPUT_ROOT.

Both submitted notebooks discover their pinned inputs under ``/kaggle/input``.
Kaggle actually mounts datasets at
``/kaggle/input/datasets/<owner>/<slug>``. This module mirrors that root locally (the
workspace root, or ``LORALLM_KAGGLE_INPUT`` when set) so a missing input is
caught here rather than after an expensive queue. ``scripts/validate_notebook``
reuses :func:`check_layout` for the same check inside the static gate.

Run from the workspace root::

    python scripts/check_input_layout.py --profile preflight
    python scripts/check_input_layout.py --profile full
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Exact Kaggle input dataset slugs. These are the paths the notebooks default
# to when LORALLM_KAGGLE_INPUT is not overridden.
INPUT_ROOTS = {
    "preflight": "/kaggle/input/datasets/uxie2000/lorallm-preflight",
    "full": "/kaggle/input/datasets/uxie2000/lorallm-full",
    "v2": "/kaggle/input/datasets/uxie2000/lorallm-v2",
    "v3": "/kaggle/input/datasets/uxie2000/lorallm-v3",
    "v4": "/kaggle/input/datasets/uxie2000/lorallm-v4",
    "v5": "/kaggle/input/datasets/uxie2000/lorallm-v5",
    "v6": "/kaggle/input/datasets/uxie2000/lorallm-v6",
    "v7": "/kaggle/input/datasets/uxie2000/lorallm-v7",
    "v8": "/kaggle/input/datasets/uxie2000/lorallm-v8",
    "v9_r64": "/kaggle/input/datasets/uxie2000/lorallm-v8",
    "v9_lr2e4": "/kaggle/input/datasets/uxie2000/lorallm-v8",
    "v9_masked_r16": "/kaggle/input/datasets/uxie2000/lorallm-v8",
    "v9_masked_r64": "/kaggle/input/datasets/uxie2000/lorallm-v8",
    "v9_masked_lr2e4": "/kaggle/input/datasets/uxie2000/lorallm-v8",
    "v9_4b_masked_r16": "/kaggle/input/datasets/uxie2000/lorallm-v8-4b",
    "v9_4b_masked_r64": "/kaggle/input/datasets/uxie2000/lorallm-v8-4b",
    "v9_4b_masked_lr2e4": "/kaggle/input/datasets/uxie2000/lorallm-v8-4b",
    "v9_4b_masked_tier4": "/kaggle/input/datasets/uxie2000/lorallm-v9-4b-tier4",
    "v9_4b_masked_tier5": "/kaggle/input/datasets/uxie2000/lorallm-v9-4b-tier5",
    "v9_4b_masked_tier6b": "/kaggle/input/datasets/uxie2000/lorallm-v9-4b-tier6b",
    "v9_4b_masked_tier7b": "/kaggle/input/datasets/uxie2000/lorallm-v9-4b-tier7b",
    "v9_4b_masked_tier8final": "/kaggle/input/datasets/uxie2000/lorallm-v9-4b-tier8final",
    "v9_4b_masked_tier8final_plus": "/kaggle/input/datasets/uxie2000/lorallm-v9-4b-tier8final-plus",
    "v9_4b_masked_tier8final_pp": "/kaggle/input/datasets/uxie2000/lorallm-v9-4b-tier8final-pp",
    "v9_4b_preflight": "/kaggle/input/datasets/uxie2000/lorallm-v8-4b",
}

# Files that must be present at the root of the attached Kaggle dataset. The
# held-out eval file is attached to both datasets but is never copied or trained
# on by the preflight notebook.
PROFILE_FILES = {
    "preflight": (
        "configs/kaggle_preflight.json",
        "configs/kaggle_full.json",
        "scripts/qwen35_chat_template.jinja",
        "data/final/train.jsonl",
        "data/final/eval.jsonl",
    ),
    "full": (
        "configs/kaggle_full.json",
        "scripts/qwen35_chat_template.jinja",
        "data/final/train.jsonl",
        "data/final/eval.jsonl",
    ),
    "v2": (
        "configs/kaggle_full_v2.json",
        "scripts/qwen35_chat_template.jinja",
        "data/final_v2/train.jsonl",
        "data/final_v2/eval.jsonl",
    ),
    "v3": (
        "configs/kaggle_full_v3.json",
        "scripts/qwen35_chat_template.jinja",
        "data/final_v3/train.jsonl",
        "data/final_v3/eval.jsonl",
    ),
    "v4": (
        "configs/kaggle_full_v4.json",
        "scripts/qwen35_chat_template.jinja",
        "data/final_v4/train.jsonl",
        "data/final_v4/eval.jsonl",
    ),
    "v5": (
        "configs/kaggle_full_v5.json",
        "scripts/qwen35_chat_template.jinja",
        "data/final_v5/train.jsonl",
        "data/final_v5/eval.jsonl",
    ),
    "v6": (
        "configs/kaggle_full_v6.json",
        "scripts/qwen35_chat_template.jinja",
        "data/final_v6/train.jsonl",
        "data/final_v6/eval.jsonl",
    ),
    "v7": (
        "configs/kaggle_full_v7.json",
        "scripts/qwen35_chat_template.jinja",
        "data/final_v7/train.jsonl",
        "data/final_v7/eval.jsonl",
    ),
    "v8": (
        "configs/kaggle_full_v8.json",
        "scripts/qwen35_chat_template.jinja",
        "data/final_v8/train.jsonl",
        "data/final_v8/eval.jsonl",
    ),
    "v9_r64": (
        "configs/kaggle_full_v9_r64.json",
        "scripts/qwen35_chat_template.jinja",
        "data/final_v8/train.jsonl",
        "data/final_v8/eval.jsonl",
    ),
    "v9_lr2e4": (
        "configs/kaggle_full_v9_lr2e4.json",
        "scripts/qwen35_chat_template.jinja",
        "data/final_v8/train.jsonl",
        "data/final_v8/eval.jsonl",
    ),
    "v9_masked_r16": (
        "configs/kaggle_full_v9_masked_r16.json",
        "scripts/masked_dataset.py",
        "scripts/qwen35_chat_template.jinja",
        "data/final_v8/train.jsonl",
        "data/final_v8/eval.jsonl",
    ),
    "v9_masked_r64": (
        "configs/kaggle_full_v9_masked_r64.json",
        "scripts/masked_dataset.py",
        "scripts/qwen35_chat_template.jinja",
        "data/final_v8/train.jsonl",
        "data/final_v8/eval.jsonl",
    ),
    "v9_masked_lr2e4": (
        "configs/kaggle_full_v9_masked_lr2e4.json",
        "scripts/masked_dataset.py",
        "scripts/qwen35_chat_template.jinja",
        "data/final_v8/train.jsonl",
        "data/final_v8/eval.jsonl",
    ),
    "v9_4b_masked_r16": (
        "configs/kaggle_full_v9_4b_masked_r16.json",
        "scripts/masked_dataset.py",
        "scripts/qwen35_chat_template.jinja",
        "data/final_v8/train.jsonl",
        "data/final_v8/eval.jsonl",
    ),
    "v9_4b_masked_r64": (
        "configs/kaggle_full_v9_4b_masked_r64.json",
        "scripts/masked_dataset.py",
        "scripts/qwen35_chat_template.jinja",
        "data/final_v8/train.jsonl",
        "data/final_v8/eval.jsonl",
    ),
    "v9_4b_masked_lr2e4": (
        "configs/kaggle_full_v9_4b_masked_lr2e4.json",
        "scripts/masked_dataset.py",
        "scripts/qwen35_chat_template.jinja",
        "data/final_v8/train.jsonl",
        "data/final_v8/eval.jsonl",
    ),
    "v9_4b_masked_tier5": (
        "configs/kaggle_full_v9_4b_masked_tier5.json",
        "scripts/masked_dataset.py",
        "scripts/qwen35_chat_template.jinja",
        "data/final_tier5/train.jsonl",
        "data/final_tier5/eval.jsonl",
    ),
    "v9_4b_masked_tier4": (
        "configs/kaggle_full_v9_4b_masked_tier4.json",
        "scripts/masked_dataset.py",
        "scripts/qwen35_chat_template.jinja",
        "data/final_tier4/train.jsonl",
        "data/final_tier4/eval.jsonl",
    ),
    "v9_4b_masked_tier6b": (
        "configs/kaggle_full_v9_4b_masked_tier6b.json",
        "scripts/masked_dataset.py",
        "scripts/qwen35_chat_template.jinja",
        "data/final_tier6b/train.jsonl",
        "data/final_tier6b/eval.jsonl",
    ),
    "v9_4b_masked_tier7b": (
        "configs/kaggle_full_v9_4b_masked_tier7b.json",
        "scripts/masked_dataset.py",
        "scripts/qwen35_chat_template.jinja",
        "data/final_tier7b/train.jsonl",
        "data/final_tier7b/eval.jsonl",
    ),
    "v9_4b_masked_tier8final": (
        "configs/kaggle_full_v9_4b_masked_tier8final.json",
        "scripts/masked_dataset.py",
        "scripts/qwen35_chat_template.jinja",
        "data/final_tier8final/train.jsonl",
        "data/final_tier8final/eval.jsonl",
    ),
    "v9_4b_masked_tier8final_plus": (
        "configs/kaggle_full_v9_4b_masked_tier8final_plus.json",
        "scripts/masked_dataset.py",
        "scripts/qwen35_chat_template.jinja",
        "data/final_tier8final_plus/train.jsonl",
        "data/final_tier8final_plus/eval.jsonl",
    ),
    "v9_4b_masked_tier8final_pp": (
        "configs/kaggle_full_v9_4b_masked_tier8final_pp.json",
        "scripts/masked_dataset.py",
        "scripts/qwen35_chat_template.jinja",
        "data/final_tier8final_pp/train.jsonl",
        "data/final_tier8final_pp/eval.jsonl",
    ),
    "v9_4b_preflight": (
        "configs/kaggle_full_v9_4b_preflight.json",
        "scripts/masked_dataset.py",
        "scripts/qwen35_chat_template.jinja",
        "data/final_v8/train.jsonl",
        "data/final_v8/eval.jsonl",
    ),
}


def check_layout(profile: str = "preflight", input_root: str | Path | None = None) -> dict:
    """Return a pass/fail report for a local mirror of the notebook INPUT_ROOT."""
    if profile not in INPUT_ROOTS:
        raise ValueError(f"unknown layout profile: {profile!r}")
    root = Path(input_root) if input_root is not None else Path(
        os.environ.get("LORALLM_KAGGLE_INPUT", str(ROOT))
    )
    required = list(PROFILE_FILES[profile])
    present = [rel for rel in required if (root / rel).is_file()]
    missing = [rel for rel in required if rel not in present]
    return {
        "profile": profile,
        "kaggle_input_root": INPUT_ROOTS[profile],
        "checked_root": str(root),
        "required": required,
        "present": present,
        "missing": missing,
        "ok": not missing,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=sorted(INPUT_ROOTS), default="preflight")
    parser.add_argument(
        "--input-root", type=Path, default=None,
        help="local mirror of the Kaggle INPUT_ROOT (default: "
             "LORALLM_KAGGLE_INPUT or the workspace root)",
    )
    args = parser.parse_args(argv)
    result = check_layout(args.profile, args.input_root)
    print(f"INPUT LAYOUT {result['profile']}: root={result['checked_root']} "
          f"(kaggle={result['kaggle_input_root']})")
    for rel in result["required"]:
        print(f"  {'OK     ' if rel in result['present'] else 'MISSING'} {rel}")
    if result["ok"]:
        print("INPUT LAYOUT OK")
        return
    print("INPUT LAYOUT FAILED: missing " + ", ".join(result["missing"]),
          file=sys.stderr)
    raise SystemExit(1)


if __name__ == "__main__":
    main()
