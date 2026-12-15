#!/usr/bin/env python3
"""Merge a LoRA adapter into a BF16 base, tensor by tensor (streaming).

The 6 GB GPU / 16 GB RAM operator PC cannot load a 9 GB BF16 master in
FP32, so this merger never materializes the full model: each base tensor
is read from its shard, merged in FP32 (base + scaling * B@A), cast back to
the base dtype, and written into planned output shards. Peak RAM is a few
hundred MB regardless of model size.

    python scripts/merge_adapter.py \
        --base <base_snapshot_dir> --adapter <adapter_dir> --out <merged_dir>

Adapter keys look like
``base_model.model.model.language_model.layers.0.mlp.gate_proj.lora_A.weight``;
the base key is the same path without the ``base_model.model.`` prefix.
Scaling is alpha/r (alpha/sqrt(r) when use_rslora is set).
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


def _scaling(adapter_config: dict) -> float:
    rank = int(adapter_config["r"])
    alpha = float(adapter_config.get("lora_alpha", rank))
    if adapter_config.get("use_rslora"):
        return alpha / (rank ** 0.5)
    return alpha / rank


def _lora_pairs(adapter_keys: list[str]) -> dict[str, tuple[str, str]]:
    """Map base tensor key -> (lora_A key, lora_B key)."""
    pairs: dict[str, tuple[str, str]] = {}
    for key in adapter_keys:
        for suffix, slot in ((".lora_A.weight", 0), (".lora_B.weight", 1)):
            if key.endswith(suffix):
                base_key = key[: -len(suffix)] + ".weight"
                prefix = "base_model.model."
                if base_key.startswith(prefix):
                    base_key = base_key[len(prefix):]
                pairs.setdefault(base_key, [None, None])[slot] = key
                break
    result = {}
    for base_key, (a_key, b_key) in pairs.items():
        if a_key is None or b_key is None:
            raise ValueError(f"incomplete LoRA pair for {base_key}: A={a_key} B={b_key}")
        result[base_key] = (a_key, b_key)
    return result


def merge(base_dir: Path, adapter_dir: Path, out_dir: Path,
          max_shard_bytes: int = 5_000_000_000) -> dict:
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    base_dir = Path(base_dir)
    adapter_dir = Path(adapter_dir)
    out_dir = Path(out_dir)
    adapter_config = json.loads((adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))
    scaling = _scaling(adapter_config)

    index_path = base_dir / "model.safetensors.index.json"
    if index_path.is_file():
        weight_map = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
    else:
        single = base_dir / "model.safetensors"
        if not single.is_file():
            raise FileNotFoundError(f"no model.safetensors index or file in {base_dir}")
        with safe_open(str(single), framework="pt") as handle:
            weight_map = {key: "model.safetensors" for key in handle.keys()}

    adapter_path = adapter_dir / "adapter_model.safetensors"
    with safe_open(str(adapter_path), framework="pt") as handle:
        adapter_keys = list(handle.keys())
    pairs = _lora_pairs(adapter_keys)
    if not pairs:
        raise RuntimeError(
            f"no LoRA pairs found in adapter {adapter_dir} "
            f"({len(adapter_keys)} tensors) — refusing to write an "
            "unmerged copy that looks like a successful merge "
            "(review 2026-12-15)"
        )

    # Plan output shards from per-tensor byte sizes (header metadata only).
    shard_files = sorted(set(weight_map.values()))
    sizes: dict[str, int] = {}
    for shard in shard_files:
        with safe_open(str(base_dir / shard), framework="pt") as handle:
            for key in handle.keys():
                sl = handle.get_slice(key)
                nbytes = 1
                for dim in sl.get_shape():
                    nbytes *= dim
                dtype = sl.get_dtype()
                bytes_per = {"BF16": 2, "F16": 2, "F32": 4, "F64": 8,
                             "I64": 8, "I32": 4, "I16": 2, "I8": 1, "BOOL": 1}.get(dtype, 2)
                sizes[key] = nbytes * bytes_per

    shard_plan: list[list[str]] = [[]]
    shard_bytes = 0
    for key in weight_map:
        if shard_bytes and shard_bytes + sizes[key] > max_shard_bytes:
            shard_plan.append([])
            shard_bytes = 0
        shard_plan[-1].append(key)
        shard_bytes += sizes[key]
    total_shards = len(shard_plan)

    out_dir.mkdir(parents=True, exist_ok=True)
    out_weight_map: dict[str, str] = {}
    base_handles = {
        shard: safe_open(str(base_dir / shard), framework="pt") for shard in shard_files
    }
    adapter_handle = None
    try:
        adapter_handle = safe_open(str(adapter_path), framework="pt")
        for shard_index, keys in enumerate(shard_plan, start=1):
            shard_name = (f"model-{shard_index:05d}-of-{total_shards:05d}.safetensors"
                          if total_shards > 1 else "model.safetensors")
            tensors = {}
            for key in keys:
                tensor = base_handles[weight_map[key]].get_tensor(key)
                if key in pairs:
                    a_key, b_key = pairs[key]
                    delta = (adapter_handle.get_tensor(b_key).float()
                             @ adapter_handle.get_tensor(a_key).float())
                    tensor = (tensor.float() + scaling * delta).to(tensor.dtype)
                tensors[key] = tensor
                out_weight_map[key] = shard_name
            save_file(tensors, str(out_dir / shard_name), metadata={"format": "pt"})
    finally:
        for handle in base_handles.values():
            del handle
        del adapter_handle

    missing = set(pairs) - set(weight_map)
    if missing:
        raise ValueError(f"LoRA targets missing from base (first 5): {sorted(missing)[:5]}")

    if total_shards > 1:
        index = {
            "metadata": {"total_size": sum(sizes.values())},
            "weight_map": out_weight_map,
        }
        (out_dir / "model.safetensors.index.json").write_text(
            json.dumps(index, indent=2) + "\n", encoding="utf-8", newline="\n")

    for name in ("config.json", "generation_config.json", "tokenizer.json",
                 "tokenizer_config.json", "chat_template.jinja",
                 "processor_config.json", "special_tokens_map.json"):
        src = base_dir / name
        if src.is_file():
            shutil.copyfile(src, out_dir / name)

    return {
        "scaling": scaling,
        "tensors": len(weight_map),
        "merged_tensors": len(pairs),
        "shards": total_shards,
        "out_dir": str(out_dir),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--adapter", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-shard-gb", type=float, default=5.0)
    args = ap.parse_args()
    report = merge(args.base, args.adapter, args.out,
                   max_shard_bytes=int(args.max_shard_gb * 1e9))
    (args.out / "merge_report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
