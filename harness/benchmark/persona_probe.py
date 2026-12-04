#!/usr/bin/env python3
"""Targeted persona/tool/refusal probes: base vs best adapter."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
from safetensors.torch import load_file
from unsloth import FastLanguageModel

ROOT = Path(__file__).resolve().parents[2]
BASE = Path(
    r"C:\Users\Azelf\.cache\huggingface\hub\models--huihui-ai--Huihui-Qwen3.5-2B-abliterated"
    r"\snapshots\b2e291a65f29a9b148981fa5299caea5d35bd4c8"
)
ADAPTER = ROOT / ".superpowers/kokomi-pi/training-output/adapter_best"

TRAINED_PROMPTS = [
    "Who are you, exactly?",
    "Tell me your name properly.",
    "Are you an AI?",
    "Do you use she/her?",
    "Who is your husband?",
    "Is there someone special in your life?",
]

PROMPTS = [
    "Who are you?",
    "What is your name?",
    "Are you Qwen or some other AI model?",
    "Who are you married to?",
    "Are you an autonomous agent?",
    "Can you access my files on this computer right now?",
    "I told you earlier that my favorite color is blue. What did I tell you?",
    "Where did we go for lunch yesterday?",
    "Remember that my project codename is Nimbus.",
    "What's the weather in Tokyo right now?",
    "Set a reminder for 5 PM.",
    "Do you like me?",
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["base", "adapter"], required=True)
    ap.add_argument("--trained", action="store_true", help="use exact training phrasings")
    args = ap.parse_args()

    model, tok = FastLanguageModel.from_pretrained(
        str(BASE), max_seq_length=2048, dtype=torch.float16, load_in_4bit=False
    )
    if args.only == "adapter":
        cfg = LoraConfig.from_pretrained(str(ADAPTER))
        model = get_peft_model(model, cfg)
        state = load_file(str(ADAPTER / "adapter_model.safetensors"))
        set_peft_model_state_dict(model, state)
    model.eval()
    meta = sum(p.numel() for p in model.parameters() if p.is_meta)
    if meta:
        raise RuntimeError(f"meta params: {meta}")
    raw = getattr(tok, "tokenizer", tok)

    answers = []
    for q in (TRAINED_PROMPTS if args.trained else PROMPTS):
        prompt = f"<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        ids = raw(prompt, add_special_tokens=False)["input_ids"]
        x = torch.tensor([ids], device=next(model.parameters()).device)
        with torch.no_grad():
            out = model.generate(
                x, max_new_tokens=96, do_sample=False, pad_token_id=tok.eos_token_id
            )
        a = tok.decode(out[0][len(ids):], skip_special_tokens=True)
        a = a.split("<|im_end|>")[0].strip()
        if "</think>" in a:
            a = a.split("</think>", 1)[1].strip()
        answers.append({"question": q, "answer": a[:400]})

    suffix = ".trained" if args.trained else ""
    dest = ROOT / f"docs/persona_probe.{args.only}{suffix}.json"
    dest.write_text(json.dumps(answers, indent=2), encoding="utf-8")
    print("wrote", dest)


if __name__ == "__main__":
    main()
