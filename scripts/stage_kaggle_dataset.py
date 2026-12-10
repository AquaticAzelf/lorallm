#!/usr/bin/env python3
"""Stage a Kaggle dataset directory from a pinned file list, with a manifest.

Replaces ad-hoc manual copying (which once staged a stale benchmark script).
Writes dataset-metadata.json and manifest.json (sha256 per file) into the
output directory. The benchmark/training notebooks can verify the manifest
before running, so a stale snapshot fails loudly instead of silently.

Examples:
    python scripts/stage_kaggle_dataset.py --purpose training --run v8 --out stage/v8
    python scripts/stage_kaggle_dataset.py --purpose training --run v9_4b_masked_r16 \
        --out stage/v9_4b --extra-files configs/kaggle_full_v9_4b_masked_r64.json \
        --extra-files configs/kaggle_full_v9_4b_masked_lr2e4.json \
        --extra-files configs/kaggle_full_v9_4b_preflight.json
    python scripts/stage_kaggle_dataset.py --purpose benchmark \
        --out stage/bench --checkpoints .superpowers/kaggle-v8-output/lorallm_full/trainer
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

ADAPTER_FILES = ("adapter_config.json", "adapter_model.safetensors")


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def pinned_files(purpose: str, run: str | None) -> list[str]:
    if purpose == "training":
        if not run:
            raise ValueError("--run is required for training staging")
        # Data paths come from the run config (Tier-4/5+ arms point at
        # final_tierN, older runs at final_v8); hardcoding final_v8 here
        # once would have staged the wrong dataset for tier arms.
        config_path = ROOT / "configs" / f"kaggle_full_{run}.json"
        config = json.loads(config_path.read_text(encoding="utf-8"))
        return [
            f"configs/kaggle_full_{run}.json",
            "scripts/masked_dataset.py",
            "scripts/qwen35_chat_template.jinja",
            config.get("dataset", "data/final_v8/train.jsonl"),
            config.get("eval_dataset", "data/final_v8/eval.jsonl"),
        ]
    if purpose == "benchmark":
        return [
            "scripts/benchmark_v8.py",
            "scripts/tool_schemas.py",
            "scripts/frontier_lite.py",
            "data/final_v8/eval.jsonl",
            "data/final_v8/general.jsonl",
            "data/final_v8/probe.jsonl",
        ]
    raise ValueError(f"unknown purpose {purpose!r}")


def stage(
    out: Path,
    files: list[str],
    checkpoints_dir: Path | None = None,
    dataset_slug: str | None = None,
    title: str | None = None,
) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    entries: list[dict] = []

    def copy_one(src_rel: str, dst_rel: str | None = None) -> None:
        src = ROOT / src_rel
        if not src.is_file():
            raise FileNotFoundError(f"pinned file missing: {src_rel}")
        rel = dst_rel or src_rel
        dst = out / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
        entries.append({"path": rel, "sha256": sha256_of(dst), "bytes": dst.stat().st_size})

    for rel in files:
        copy_one(rel)

    checkpoint_names: list[str] = []
    if checkpoints_dir is not None:
        trainer = checkpoints_dir
        candidates = sorted(p for p in trainer.glob("checkpoint-*") if p.is_dir())
        # adapter_best lives beside trainer/ in the downloaded output layout.
        best = trainer.parent / "adapter_best"
        if best.is_dir():
            candidates.append(best)
        if not candidates:
            raise FileNotFoundError(f"no checkpoints found under {trainer}")
        for checkpoint in candidates:
            checkpoint_names.append(checkpoint.name)
            for name in ADAPTER_FILES:
                src = checkpoint / name
                if not src.is_file():
                    raise FileNotFoundError(f"missing {name} in {checkpoint}")
                copy_one(str(src.relative_to(ROOT)) if src.is_relative_to(ROOT) else str(src),
                         f"checkpoints/{checkpoint.name}/{name}")

    manifest = {
        "files": entries,
        "checkpoints": checkpoint_names,
    }
    (out / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    return manifest


def write_metadata(out: Path, slug: str, title: str, description: str) -> None:
    metadata = {
        "title": title,
        "id": slug,
        "licenses": [{"name": "other"}],
        "description": description,
    }
    (out / "dataset-metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8", newline="\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--purpose", choices=["training", "benchmark"], required=True)
    ap.add_argument("--run", default=None, help="training run name, e.g. v8 or v9_masked_r16")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--checkpoints", type=Path, default=None,
                    help="trainer dir with checkpoint-* (benchmark purpose)")
    ap.add_argument("--extra-files", action="append", default=[])
    ap.add_argument("--dataset-slug", default=None)
    ap.add_argument("--dataset-title", default=None)
    args = ap.parse_args()

    files = pinned_files(args.purpose, args.run) + list(args.extra_files)
    manifest = stage(args.out, files, args.checkpoints)
    slug = args.dataset_slug or f"uxie2000/lorallm-{args.run or 'benchmark-inputs'}"
    title = args.dataset_title or f"Lorallm {args.run or 'benchmark'} inputs"
    write_metadata(args.out, slug, title,
                   f"Staged by scripts/stage_kaggle_dataset.py ({args.purpose}). "
                   "See manifest.json for sha256 of every file.")
    total = sum(entry["bytes"] for entry in manifest["files"])
    print(f"staged {len(manifest['files'])} files ({total / 1e6:.1f} MB) -> {args.out}")
    print(f"checkpoints: {manifest['checkpoints']}")
    print(f"dataset slug: {slug}")


if __name__ == "__main__":
    main()
