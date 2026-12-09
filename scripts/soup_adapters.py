#!/usr/bin/env python3
"""Average LoRA adapter checkpoints into one adapter (model soup).

Zero-GPU win from the improvement roadmap: averaging weights of checkpoints
from the same run often beats picking a single one. Inputs must share the same
adapter config and tensor keys.

    python scripts/soup_adapters.py --inputs ckpt-1200 ckpt-1400 ckpt-1600 --out soup
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


def soup(inputs: list[Path], out: Path) -> Path:
    from safetensors.torch import load_file, save_file

    if len(inputs) < 2:
        raise ValueError("need at least two adapters to soup")
    configs = [json.loads((path / "adapter_config.json").read_text(encoding="utf-8"))
               for path in inputs]
    for other in configs[1:]:
        if other.get("r") != configs[0].get("r") or other.get("lora_alpha") != configs[0].get("lora_alpha"):
            raise ValueError("adapter configs differ (r or lora_alpha)")
    tensors = [load_file(str(path / "adapter_model.safetensors")) for path in inputs]
    keys = set(tensors[0])
    for state in tensors[1:]:
        if set(state) != keys:
            raise ValueError("adapter tensor keys differ")
    averaged = {}
    for key in keys:
        stack = [state[key].float() for state in tensors]
        shape = stack[0].shape
        if any(item.shape != shape for item in stack):
            raise ValueError(f"shape mismatch for {key}")
        averaged[key] = sum(stack) / len(stack)
        averaged[key] = averaged[key].to(tensors[0][key].dtype)
    out.mkdir(parents=True, exist_ok=True)
    save_file(averaged, str(out / "adapter_model.safetensors"))
    shutil.copyfile(inputs[0] / "adapter_config.json", out / "adapter_config.json")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    target = soup([Path(p) for p in args.inputs], Path(args.out))
    print(f"souped {len(args.inputs)} adapters -> {target}")


if __name__ == "__main__":
    main()
