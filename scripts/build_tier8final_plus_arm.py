#!/usr/bin/env python3
"""Derive Tier-8final+ arm from Tier-8final arm. Data-only delta (+36 DeepSeek rows):
16,881 rendered -> 19,348 masked -> 2,420 steps."""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SOURCE_NAME = "v9_4b_masked_tier8final"
ARM_NAME = "v9_4b_masked_tier8final_plus"
SOURCE_CONFIG_PATH = ROOT / "configs" / f"kaggle_full_{SOURCE_NAME}.json"
SOURCE_NOTEBOOK_PATH = ROOT / "notebooks" / f"kaggle_full_{SOURCE_NAME}.ipynb"
ARM_CONFIG_PATH = ROOT / "configs" / f"kaggle_full_{ARM_NAME}.json"
ARM_NOTEBOOK_PATH = ROOT / "notebooks" / f"kaggle_full_{ARM_NAME}.ipynb"

MASKED_EXAMPLES = 19348
MASKED_STEPS = 2420
RENDERED_ROWS = 16881

TRANSFORMS = (
    ("(v9_4b tier8final-data arm)", "(v9_4b tier8final_plus-data arm)"),
    ("data/final_tier8final/", "data/final_tier8final_plus/"),
    ("kaggle_full_v9_4b_masked_tier8final", "kaggle_full_v9_4b_masked_tier8final_plus"),
    ("19312", str(MASKED_EXAMPLES)),
    ("2414", str(MASKED_STEPS)),
    ("16,845 rendered rows", f"{RENDERED_ROWS:,} rendered rows"),
    ("16845", str(RENDERED_ROWS)),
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
        raise RuntimeError(f"zero-hit transforms: {missed!r}")
    return nb

def build_config():
    cfg = json.loads(SOURCE_CONFIG_PATH.read_text(encoding="utf-8"))
    if cfg.get("dataset") != "data/final_tier8final/train.jsonl" or cfg.get("max_steps") != 2414:
        raise RuntimeError("source config drifted")
    cfg["name"] = f"kaggle_full_{ARM_NAME}"
    cfg["dataset"] = "data/final_tier8final_plus/train.jsonl"
    cfg["eval_dataset"] = "data/final_tier8final_plus/eval.jsonl"
    cfg["max_steps"] = MASKED_STEPS
    return cfg

def _dump_nb(nb):
    return json.dumps(nb, indent=1, ensure_ascii=False) + "\n"

def _dump_cfg(cfg):
    return json.dumps(cfg, indent=2, sort_keys=True) + "\n"

def write_all():
    ARM_CONFIG_PATH.write_text(_dump_cfg(build_config()), encoding="utf-8", newline="\n")
    ARM_NOTEBOOK_PATH.write_text(_dump_nb(build_notebook()), encoding="utf-8", newline="\n")
    print(f"wrote tier8final_plus arm ({MASKED_EXAMPLES} -> {MASKED_STEPS})")

def check_all():
    fails = []
    for path, exp, label in ((ARM_CONFIG_PATH, _dump_cfg(build_config()), "config"),
                             (ARM_NOTEBOOK_PATH, _dump_nb(build_notebook()), "notebook")):
        if (path.read_text(encoding="utf-8") if path.is_file() else "") != exp:
            fails.append(label)
    if fails:
        print(f"DRIFT: {fails}", file=sys.stderr); raise SystemExit(1)
    print(f"NOTEBOOK IN SYNC: {ARM_NAME}")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    check_all() if a.check else write_all()

if __name__ == "__main__":
    main()
