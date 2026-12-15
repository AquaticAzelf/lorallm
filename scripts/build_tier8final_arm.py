#!/usr/bin/env python3
"""Derive the Tier-8final masked training arm from the Tier-5 arm.

Tier-8final data: Tier-22 minus audit exclusions/extras + Tier-7b repairs =
16,845 rendered rows -> 19,312 masked examples -> 2,414 steps at eff-batch 16 x 2ep.
Source is the Tier-5 arm (proven recipe); transforms asserted to hit.

    python scripts/build_tier8final_arm.py            # write arm
    python scripts/build_tier8final_arm.py --check    # verify sync
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SOURCE_NAME = "v9_4b_masked_tier5"
ARM_NAME = "v9_4b_masked_tier8final"
SOURCE_CONFIG_PATH = ROOT / "configs" / f"kaggle_full_{SOURCE_NAME}.json"
SOURCE_NOTEBOOK_PATH = ROOT / "notebooks" / f"kaggle_full_{SOURCE_NAME}.ipynb"
ARM_CONFIG_PATH = ROOT / "configs" / f"kaggle_full_{ARM_NAME}.json"
ARM_NOTEBOOK_PATH = ROOT / "notebooks" / f"kaggle_full_{ARM_NAME}.ipynb"

MASKED_EXAMPLES = 19312
MASKED_STEPS = 2414
RENDERED_ROWS = 16845

OFFICIAL_MODEL = "Qwen/Qwen3.5-4B"
ABLITERATED_MODEL = "huihui-ai/Huihui-Qwen3.5-4B-abliterated"

TRANSFORMS = (
    (f"kaggle_full_{SOURCE_NAME}", f"kaggle_full_{ARM_NAME}"),
    ("data/final_tier5/", "data/final_tier8final/"),
    (ABLITERATED_MODEL, OFFICIAL_MODEL),
    ("16677", str(MASKED_EXAMPLES)),
    ("2086", str(MASKED_STEPS)),
    ("15,117 rendered rows", f"{RENDERED_ROWS:,} rendered rows"),
    ("15117", str(RENDERED_ROWS)),
    ("(v9_4b tier5-data arm)", "(v9_4b tier8final-data arm)"),
)

def _transform(text, counts):
    for i, (old, new) in enumerate(TRANSFORMS):
        counts[i] += text.count(old)
        text = text.replace(old, new)
    return text

def build_notebook():
    nb = json.loads(SOURCE_NOTEBOOK_PATH.read_text(encoding="utf-8"))
    counts = [0] * len(TRANSFORMS)
    for cell in nb["cells"]:
        src = cell["source"]
        text = "".join(src) if isinstance(src, list) else str(src)
        cell["source"] = _transform(text, counts).splitlines(keepends=True)
    missed = [TRANSFORMS[i][0] for i, c in enumerate(counts) if c < 1]
    if missed:
        raise RuntimeError(f"build_tier8final_arm: zero-hit transforms: {missed!r}")
    return nb

def build_config():
    cfg = json.loads(SOURCE_CONFIG_PATH.read_text(encoding="utf-8"))
    if cfg.get("dataset") != "data/final_tier5/train.jsonl" or cfg.get("max_steps") != 2086:
        raise RuntimeError("build_tier8final_arm: source config drifted")
    cfg["name"] = f"kaggle_full_{ARM_NAME}"
    cfg["model"] = OFFICIAL_MODEL  # clean Apache redistribution (operator 2026-12-15)
    cfg["dataset"] = "data/final_tier8final/train.jsonl"
    cfg["eval_dataset"] = "data/final_tier8final/eval.jsonl"
    cfg["max_steps"] = MASKED_STEPS
    return cfg

def _dump_nb(nb):
    return json.dumps(nb, indent=1, ensure_ascii=False) + "\n"

def _dump_cfg(cfg):
    return json.dumps(cfg, indent=2, sort_keys=True) + "\n"

def write_all():
    ARM_CONFIG_PATH.write_text(_dump_cfg(build_config()), encoding="utf-8", newline="\n")
    ARM_NOTEBOOK_PATH.write_text(_dump_nb(build_notebook()), encoding="utf-8", newline="\n")
    print(f"wrote tier8final arm ({MASKED_EXAMPLES} examples -> {MASKED_STEPS} steps)")

def check_all():
    fails = []
    for path, exp, label in ((ARM_CONFIG_PATH, _dump_cfg(build_config()), "config"),
                             (ARM_NOTEBOOK_PATH, _dump_nb(build_notebook()), "notebook")):
        if (path.read_text(encoding="utf-8") if path.is_file() else "") != exp:
            fails.append(label)
    if fails:
        print(f"DRIFT: {fails}", file=sys.stderr)
        raise SystemExit(1)
    print(f"NOTEBOOK IN SYNC: {ARM_NAME} ({MASKED_EXAMPLES} -> {MASKED_STEPS})")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    check_all() if a.check else write_all()

if __name__ == "__main__":
    main()
