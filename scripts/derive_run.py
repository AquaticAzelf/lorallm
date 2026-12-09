#!/usr/bin/env python3
"""Derive a new training run (config + notebook) from an existing one.

The notebook is copied and its run name replaced everywhere; the config is
copied and the requested keys are overridden. Deterministic: re-running gives
byte-identical files, and --check verifies both artifacts are in sync.

    python scripts/derive_run.py --source v8 --name v9_r64 --set lora_rank=64
    python scripts/derive_run.py --source v8 --name v9_lr2e4 --set learning_rate=2e-4
    python scripts/derive_run.py --source v8 --name v9_r64 --set lora_rank=64 --check
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _cast(value: str):
    for caster in (int, float):
        try:
            return caster(value)
        except ValueError:
            pass
    lowered = value.lower()
    if lowered in ("true", "false"):
        return lowered == "true"
    return value


def derive(source: str, name: str, overrides: dict) -> tuple[dict, dict]:
    source_config = json.loads((ROOT / "configs" / f"kaggle_full_{source}.json")
                               .read_text(encoding="utf-8"))
    source_notebook = json.loads((ROOT / "notebooks" / f"kaggle_full_{source}.ipynb")
                                 .read_text(encoding="utf-8"))
    config = dict(source_config)
    config.update(overrides)
    config["name"] = f"kaggle_full_{name}"
    notebook = json.loads(json.dumps(source_notebook))
    old_name = f"kaggle_full_{source}"
    new_name = f"kaggle_full_{name}"
    for cell in notebook["cells"]:
        cell["source"] = [line.replace(old_name, new_name) for line in cell["source"]]
    return config, notebook


def write(config: dict, notebook: dict, name: str) -> None:
    (ROOT / "configs" / f"kaggle_full_{name}.json").write_text(
        json.dumps(config, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    (ROOT / "notebooks" / f"kaggle_full_{name}.ipynb").write_text(
        json.dumps(notebook, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    overrides = {}
    for item in args.set:
        key, _, value = item.partition("=")
        if not key or not _:
            raise SystemExit(f"bad --set {item!r}; expected KEY=VALUE")
        overrides[key] = _cast(value)
    config, notebook = derive(args.source, args.name, overrides)
    expected_config = json.dumps(config, indent=2, sort_keys=True) + "\n"
    expected_notebook = json.dumps(notebook, indent=1, ensure_ascii=False) + "\n"
    if args.check:
        actual_config = (ROOT / "configs" / f"kaggle_full_{args.name}.json").read_text(encoding="utf-8")
        actual_notebook = (ROOT / "notebooks" / f"kaggle_full_{args.name}.ipynb").read_text(encoding="utf-8")
        if actual_config != expected_config or actual_notebook != expected_notebook:
            print("RUN DRIFT: regenerate with scripts/derive_run.py", file=sys.stderr)
            raise SystemExit(1)
        print("RUN IN SYNC:", args.name)
        return
    write(config, notebook, args.name)
    print(f"wrote configs/kaggle_full_{args.name}.json and notebooks/kaggle_full_{args.name}.ipynb")


if __name__ == "__main__":
    main()
