"""Deterministically build the base-only v9_4b benchmark notebook (G3).

Fresh simple notebook (not derived from the v8 checkpoint-ranking bench):
copies scripts+data from the staged benchmark dataset, requires
``manifest.json`` and verifies sha256 for ``scripts/benchmark_v8.py``,
``scripts/tool_schemas.py`` and the three ``data/final_v8/*.jsonl`` files
(fail loudly on missing/mismatch), installs the pinned stack, downloads
the 4B abliterated base, sets ``LORALLM_BASE``, runs the base-only
benchmark and prints the result.

    python scripts/build_benchmark_notebook_v9_4b.py            # write
    python scripts/build_benchmark_notebook_v9_4b.py --check    # verify
"""

from __future__ import annotations

import argparse
import json
import sys
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NOTEBOOK_PATH = ROOT / "notebooks" / "kaggle_benchmark_v9_4b.ipynb"

CELLS = [
    ("markdown", r'''
        # v9_4b base-only benchmark on Kaggle T4 (G3)

        Scores the untrained `huihui-ai/Huihui-Qwen3.5-4B-abliterated` base on the
        full held-out sets (320 behavior, 200 general, 120 probe). Mechanical
        gates only. Inputs come from the manifest-verified staged benchmark
        dataset; a missing or mismatching `manifest.json` fails loudly.
        Writes `benchmark_v9_4b_base.json` to `/kaggle/working`.
    '''),
    ("code", r'''
        # CELL_KIND: config
        # Copy the staged inputs and verify the manifest before anything runs.
        import hashlib
        import json
        import os
        import shutil
        import subprocess
        import sys
        from pathlib import Path

        INPUT_BASE = Path(os.environ.get('LORALLM_KAGGLE_INPUT', '/kaggle/input'))
        WORKDIR = Path('/kaggle/working/lorallm_bench_v9_4b')
        WORKDIR.mkdir(parents=True, exist_ok=True)
        marker = next(INPUT_BASE.rglob('scripts/benchmark_v8.py'), None)
        if marker is None:
            raise RuntimeError('benchmark input dataset not attached')
        INPUT_ROOT = marker.parent.parent
        for rel in ('scripts', 'data/final_v8'):
            src = INPUT_ROOT / rel
            if not src.is_dir():
                raise RuntimeError('missing attached input: ' + rel)
            dst = WORKDIR / rel
            if dst.exists():
                shutil.rmtree(dst)
            shutil.copytree(src, dst)

        manifest_path = INPUT_ROOT / 'manifest.json'
        if not manifest_path.is_file():
            raise RuntimeError('manifest.json missing from staged benchmark dataset: ' + str(manifest_path))
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        expected = {entry['path']: entry['sha256'] for entry in manifest['files']}
        for rel in ('scripts/benchmark_v8.py', 'scripts/tool_schemas.py',
                    'data/final_v8/eval.jsonl', 'data/final_v8/general.jsonl',
                    'data/final_v8/probe.jsonl'):
            if rel not in expected:
                raise RuntimeError('manifest.json missing entry for: ' + rel)
            copied = WORKDIR / rel
            if not copied.is_file():
                raise RuntimeError('staged file missing after copy: ' + rel)
            actual = hashlib.sha256(copied.read_bytes()).hexdigest()
            if actual != expected[rel]:
                raise RuntimeError('manifest sha256 mismatch for ' + rel + ': staged copy is stale')
        print('manifest verified:', len(expected), 'files')

        print('data rows:', {name: sum(1 for _ in (WORKDIR / 'data/final_v8' / name).open())
                            for name in ('eval.jsonl', 'general.jsonl', 'probe.jsonl')})
    '''),
    ("code", r'''
        # CELL_KIND: environment
        # Install the pinned stack with allowlisted flags only.
        subprocess.check_call([
            sys.executable, '-m', 'pip', 'install',
            '--disable-pip-version-check', '--no-cache-dir', '--upgrade',
            'unsloth==2026.11.12', 'transformers==5.17.0', 'trl==1.15.0', 'peft==0.22.0',
        ])
    '''),
    ("code", r'''
        # CELL_KIND: run
        # Download the 4B base and score it (base only, no adapter).
        from huggingface_hub import snapshot_download
        import torch

        print('GPU =', torch.cuda.get_device_name(0))
        base = snapshot_download('huihui-ai/Huihui-Qwen3.5-4B-abliterated')
        env = dict(os.environ, LORALLM_BASE=base)

        subprocess.check_call(
            [sys.executable, 'scripts/benchmark_v8.py', '--only', 'base',
             '--max-new', '96', '--out', 'benchmark_v9_4b_base.json'],
            cwd=WORKDIR, env=env)
        result_path = WORKDIR / 'benchmark_v9_4b_base.json'
        if not result_path.is_file():
            raise RuntimeError('benchmark result missing: ' + str(result_path))
        print(result_path.read_text(encoding='utf-8'))
    '''),
]


def cell_source(text: str) -> str:
    """Dedent a cell body and normalize it to trailing-newline-free text."""
    return textwrap.dedent(text).strip("\n")


def build_notebook() -> dict:
    """Return the deterministic notebook document."""
    cells = []
    for kind, text in CELLS:
        source = cell_source(text)
        cell = {
            "cell_type": kind,
            "metadata": {},
            "source": source.splitlines(keepends=True),
        }
        if kind == "code":
            cell["execution_count"] = None
            cell["outputs"] = []
        cells.append(cell)
    return {
        "cells": cells,
        "metadata": {
            "accelerator": "GPU",
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def write_notebook(path: Path | str | None = None) -> Path:
    """Write the notebook as deterministic UTF-8 JSON."""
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
    parser.add_argument("--check", action="store_true",
                        help="exit non-zero if the on-disk notebook differs")
    args = parser.parse_args()
    expected = json.dumps(build_notebook(), indent=1, ensure_ascii=False) + "\n"
    if args.check:
        actual = args.output.read_text(encoding="utf-8") if args.output.is_file() else ""
        if actual != expected:
            print("NOTEBOOK DRIFT: regenerate with scripts/build_benchmark_notebook_v9_4b.py",
                  file=sys.stderr)
            raise SystemExit(1)
        print("NOTEBOOK IN SYNC:", args.output)
    else:
        print(write_notebook(args.output))


if __name__ == "__main__":
    main()
