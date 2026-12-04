#!/usr/bin/env python3
"""Merge the best LoRA adapter into a local FP16 copy for standard eval tools."""

from __future__ import annotations

import torch
from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
from safetensors.torch import load_file
from unsloth import FastLanguageModel

BASE = r"C:\Users\Azelf\.cache\huggingface\hub\models--huihui-ai--Huihui-Qwen3.5-2B-abliterated\snapshots\b2e291a65f29a9b148981fa5299caea5d35bd4c8"
ADAPTER = ".superpowers/kokomi-pi/training-output/adapter_best"
OUT = ".superpowers/kokomi-pi/merged-fp16"


def main() -> None:
    model, tokenizer = FastLanguageModel.from_pretrained(
        BASE, max_seq_length=2048, dtype=torch.float16, load_in_4bit=False
    )
    cfg = LoraConfig.from_pretrained(ADAPTER)
    model = get_peft_model(model, cfg)
    state = load_file(f"{ADAPTER}/adapter_model.safetensors")
    set_peft_model_state_dict(model, state)
    merged = model.merge_and_unload()
    merged.save_pretrained(OUT, safe_serialization=True)
    tokenizer.save_pretrained(OUT)
    print("saved", OUT)


if __name__ == "__main__":
    main()
