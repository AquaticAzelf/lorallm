#!/usr/bin/env python3
"""Stage ranking/frontier input datasets from a downloaded kernel output dir.

Mirrors the proven inputs layout:
  checkpoints/<ckpt>/adapter_config.json + adapter_model.safetensors
  checkpoints/adapter_best/...            (final-step copy)
  data/final_v8/{eval,general,probe}.jsonl  (held-out, identical copies)
  scripts/{benchmark_v8.py, frontier_lite.py, tool_schemas.py}
  manifest.json (sha256 for every file)

Usage: python scripts/stage_ranking_inputs.py <download_dir> <stage_dir> [--frontier-only <ckpt>] [--heldout-dir data/final_tier5]
"""
import hashlib, json, shutil, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
    dl = Path(sys.argv[1])
    stage = Path(sys.argv[2])
    frontier_only = None
    heldout_dir = ROOT / "data" / "final_tier5"
    if "--frontier-only" in sys.argv:
        frontier_only = sys.argv[sys.argv.index("--frontier-only") + 1]
    if "--heldout-dir" in sys.argv:
        heldout_dir = ROOT / sys.argv[sys.argv.index("--heldout-dir") + 1]

    lorallm = dl / "lorallm_full"
    trainer = lorallm / "trainer"
    ckpts = sorted([p for p in trainer.glob("checkpoint-*") if p.is_dir()],
                   key=lambda p: int(p.name.split("-")[1]))
    print("checkpoints:", [p.name for p in ckpts])
    if frontier_only:
        ckpts = [p for p in ckpts if p.name == frontier_only]

    if stage.exists():
        shutil.rmtree(stage)
    (stage / "checkpoints").mkdir(parents=True)
    (stage / "data" / "final_v8").mkdir(parents=True)
    (stage / "scripts").mkdir(parents=True)

    for src in ckpts:
        dst = stage / "checkpoints" / src.name
        dst.mkdir(parents=True)
        for fn in ("adapter_config.json", "adapter_model.safetensors"):
            f = src / fn
            if not f.is_file():
                # fall back to adapter_best subdir naming in some outputs
                alt = lorallm / "adapter_best" / fn
                if alt.is_file() and src.name == ckpts[-1].name:
                    f = alt
                else:
                    raise SystemExit(f"MISSING {f}")
            shutil.copyfile(f, dst / fn)
            print(f"  {src.name}/{fn}: {f.stat().st_size}B")

    best_src = None
    for cand in (lorallm / "adapter_best", lorallm / "adapter", dl / "adapter"):
        if (cand / "adapter_model.safetensors").is_file():
            best_src = cand
            break
    if best_src is None:
        best_src = ckpts[-1]
    dst_best = stage / "checkpoints" / "adapter_best"
    dst_best.mkdir(parents=True, exist_ok=True)
    for fn in ("adapter_config.json", "adapter_model.safetensors"):
        shutil.copyfile(best_src / fn, dst_best / fn)
    print(f"adapter_best <- {best_src}")

    for name in ("eval.jsonl", "general.jsonl", "probe.jsonl"):
        src = heldout_dir / name
        if not src.is_file():
            src = ROOT / "data" / "final_v8" / name
        shutil.copyfile(src, stage / "data" / "final_v8" / name)

    for name in ("benchmark_v8.py", "frontier_lite.py", "tool_schemas.py"):
        shutil.copyfile(ROOT / "scripts" / name, stage / "scripts" / name)

    files = []
    for p in sorted(stage.rglob("*")):
        if p.is_file():
            files.append({"path": p.relative_to(stage).as_posix(), "sha256": sha(p)})
    (stage / "manifest.json").write_text(
        json.dumps({"files": files}, indent=1) + "\n", encoding="utf-8")
    total = sum(p.stat().st_size for p in stage.rglob("*") if p.is_file())
    print(f"staged {len(files)} files, {total/1e6:.0f} MB -> {stage}")

if __name__ == "__main__":
    main()
