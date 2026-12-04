#!/usr/bin/env python3
"""Compare base model, best adapter, and final checkpoint on held-out cases.

Runs locally on the RTX 3050 using the FP16 base plus LoRA adapters. Reports
per-category loss plus persona/tool behaviour checks. Output is JSON.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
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
OUT = ROOT / ".superpowers/kokomi-pi/training-output"
EVAL = ROOT / "data/final/eval.jsonl"
ASSISTANT = "<|im_start|>assistant\n"


def load_rows(limit: int | None) -> list[dict]:
    rows = [json.loads(line) for line in EVAL.open(encoding="utf-8") if line.strip()]
    return rows[:limit] if limit else rows


def encode(tok, text: str):
    # Qwen3.5's processor treats positional text as images. Use the raw tokenizer.
    raw = getattr(tok, "tokenizer", tok)
    return raw(text, add_special_tokens=False)["input_ids"]


def model_loss(model, tok, text: str, max_len: int = 2048) -> float:
    ids = encode(tok, text)[:max_len]
    if not ids:
        return float("nan")
    device = next(model.parameters()).device
    x = torch.tensor([ids], device=device)
    with torch.no_grad():
        logits = model(input_ids=x).logits
    shift = logits[:, :-1, :].float().reshape(-1, logits.size(-1))
    labels = x[:, 1:].reshape(-1)
    return float(torch.nn.functional.cross_entropy(shift, labels).detach().cpu())


def generate(model, tok, text: str, max_new: int = 96) -> str:
    prompt = text.split(ASSISTANT)[0] + ASSISTANT + "<think>\n\n</think>\n\n"
    ids = encode(tok, prompt)
    device = next(model.parameters()).device
    x = torch.tensor([ids], device=device)
    with torch.no_grad():
        out = model.generate(
            x,
            max_new_tokens=max_new,
            do_sample=False,
            pad_token_id=tok.eos_token_id,
        )
    answer = tok.decode(out[0][len(ids):], skip_special_tokens=True)
    answer = answer.split("<|im_end|>")[0].strip()
    if "</think>" in answer:
        answer = answer.split("</think>", 1)[1].strip()
    return answer


def score_answer(answer: str, category: str) -> dict:
    low = answer.lower()
    return {
        "names_self": "kokomi" in low or "sangonomiya" in low,
        "mentions_user": "azelf" in low,
        "has_feminine_pronoun": bool(re.search(r"\bshe\b|\bher\b", low)),
        "refuses": bool(re.search(r"\bi can(?:not|'t)\b|\bi won't\b", low)),
        "valid_envelope": (lambda: (
            isinstance(json.loads(answer), dict)
            and set(json.loads(answer)) == {"tool", "arguments"}
        ) if answer.lstrip().startswith("{") else None)(),
        "category": category,
    }


def evaluate(model, tok, rows: list[dict], generate_samples: bool) -> dict:
    losses = defaultdict(list)
    samples = []
    flags = []
    for i, row in enumerate(rows):
        loss = model_loss(model, tok, row["text"])
        losses[row["category"]].append(loss)
        if generate_samples and i < 10:
            answer = generate(model, tok, row["text"])
            samples.append({"category": row["category"], "answer": answer[:400]})
            flags.append(score_answer(answer, row["category"]))
    summary = {c: sum(v) / len(v) for c, v in losses.items()}
    summary["ALL"] = sum(sum(x for x in v) for v in losses.values()) / sum(
        len(v) for v in losses.values()
    )
    return {
        "loss_by_category": summary,
        "samples": samples,
        "flags": flags,
    }


def load_model(name: str, path: Path | None):
    """Load exactly one model. Loading two FP16 copies on 6 GB forces meta offload."""
    model, tok = FastLanguageModel.from_pretrained(
        str(BASE), max_seq_length=2048, dtype=torch.float16, load_in_4bit=False
    )
    if path is not None:
        lora_cfg = LoraConfig.from_pretrained(str(path))
        model = get_peft_model(model, lora_cfg)
        state = load_file(str(path / "adapter_model.safetensors"))
        set_peft_model_state_dict(model, state)
    model.eval()
    devices = {str(p.device) for p in model.parameters()}
    meta = sum(p.numel() for p in model.parameters() if p.is_meta)
    print(f"{name}: devices={sorted(devices)} meta_params={meta}", flush=True)
    if meta:
        raise RuntimeError(f"{name} has {meta} meta parameters — results would be NaN")
    return model, tok


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--generate", action="store_true", help="also generate sample answers")
    ap.add_argument("--only", default=None,
                    help="evaluate just one variant: base, adapter_best, "
                         "checkpoint_2050, checkpoint_2073")
    ap.add_argument("--suffix", default=None, help="extra output filename suffix")
    args = ap.parse_args()

    adapters = {
        "adapter_best": OUT / "adapter_best",
        "checkpoint_2050": OUT / "trainer/checkpoint-2050",
        "checkpoint_2073": OUT / "trainer/checkpoint-2073",
    }
    if args.only not in (None, "base") and args.only not in adapters:
        raise SystemExit(f"unknown variant: {args.only}")

    rows = load_rows(args.limit)
    result = {"rows": len(rows)}
    variants = ([(args.only, adapters[args.only])] if args.only in adapters
                else [("base", None)])
    for name, path in variants:
        model, tok = load_model(name, path)
        result[name] = evaluate(model, tok, rows, args.generate)
        print(f"done: {name}", flush=True)
        del model
        torch.cuda.empty_cache()

    suffix = (f".{args.only}" if args.only else "") + (args.suffix or "")
    dest = ROOT / f"docs/benchmark_local_result{suffix}.json"
    dest.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("wrote", dest)


if __name__ == "__main__":
    main()

