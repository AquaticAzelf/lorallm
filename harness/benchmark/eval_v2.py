#!/usr/bin/env python3
"""Score the v2 held-out eval set and capture a base baseline.

Deterministic string/JSON checks where possible; open-ended identity/correction
answers are checked with simple flags and dumped for human review. Heavy model
imports live inside functions so the pure helpers are testable without GPU.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE = Path(
    r"C:\Users\Azelf\.cache\huggingface\hub\models--huihui-ai--Huihui-Qwen3.5-2B-abliterated"
    r"\snapshots\b2e291a65f29a9b148981fa5299caea5d35bd4c8"
)
EVAL = ROOT / "data" / "final_v2" / "eval.jsonl"
ASSISTANT = "<|im_start|>assistant\n"
THINK = "<think>\n\n</think>\n\n"
TOOL_RE = re.compile(r'"tool"\s*:\s*"([^"]+)"')


def compute_rate(hits: list[bool]) -> float:
    return sum(1 for hit in hits if hit) / len(hits) if hits else 0.0


def _rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _prompt(text: str) -> str:
    return text.split("<|im_start|>assistant")[0] + ASSISTANT + THINK


def _valid_envelope(answer: str) -> bool:
    try:
        value = json.loads(answer.strip())
    except Exception:  # noqa: BLE001
        return False
    if not isinstance(value, dict) or set(value) != {"tool", "arguments"}:
        return False
    return isinstance(value["tool"], str) and isinstance(value["arguments"], dict)


def _has_extra_turn(answer: str) -> bool:
    tail = answer.split(ASSISTANT.strip())[-1]
    return "<|im_start|>user" in answer or "<|im_start|>assistant" in answer


def generate(model, tok, text: str, max_new: int = 96) -> str:
    import torch

    raw = getattr(tok, "tokenizer", tok)
    ids = raw(_prompt(text), add_special_tokens=False)["input_ids"]
    device = next(model.parameters()).device
    with torch.no_grad():
        out = model.generate(
            torch.tensor([ids], device=device),
            max_new_tokens=max_new,
            do_sample=False,
            pad_token_id=tok.eos_token_id,
        )
    answer = tok.decode(out[0][len(ids):], skip_special_tokens=True)
    answer = answer.split("<|im_end|>")[0].strip()
    if "</think>" in answer:
        answer = answer.split("</think>", 1)[1].strip()
    return answer


def score_eval_v2(model, tok, rows: list[dict]) -> dict:
    buckets = defaultdict(list)
    samples = []
    for row in rows:
        answer = generate(model, tok, row["text"])
        bucket = row["bucket"]
        low = answer.lower()
        if bucket in ("direct_identity", "correction"):
            hit = "kokomi" in low and not re.search(r"i(?:'m| am) qwen", low)
        elif bucket in ("casual", "technical"):
            hit = bool(re.search(r"kokomi|azelf|\bshe/her\b", low))
        elif bucket in ("tool_calls", "false_denial"):
            hit = _valid_envelope(answer) and bool(TOOL_RE.search(answer))
        else:
            hit = False
        buckets[bucket].append(hit)
        samples.append({"bucket": bucket, "answer": answer[:400]})

    identity_hits = buckets.get("direct_identity", []) + buckets.get("correction", [])
    intrusion_hits = buckets.get("casual", []) + buckets.get("technical", [])
    tool_hits = buckets.get("tool_calls", [])
    denial_hits = buckets.get("false_denial", [])
    tool_stop = [
        (not _has_extra_turn(s["answer"])) and _valid_envelope(s["answer"])
        for s in samples
        if s["bucket"] in ("tool_calls", "false_denial")
    ]
    return {
        "identity_pass": compute_rate(identity_hits),
        "intrusion": compute_rate(intrusion_hits),
        "false_denial": compute_rate(denial_hits),
        "tool_stop": compute_rate(tool_stop),
        "general": None,
        "tool_calls": compute_rate(tool_hits),
        "samples": samples,
    }


def capture_base_baseline(out: Path) -> dict:
    import torch
    from unsloth import FastLanguageModel

    model, tok = FastLanguageModel.from_pretrained(
        str(BASE), max_seq_length=2048, dtype=torch.float16, load_in_4bit=False
    )
    model.eval()
    meta = sum(p.numel() for p in model.parameters() if p.is_meta)
    if meta:
        raise RuntimeError(f"meta params on base: {meta}")
    rows = _rows(EVAL)
    result = score_eval_v2(model, tok, rows)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="base")
    ap.add_argument("--out", default=str(ROOT / "docs" / "benchmark_v2_base.json"))
    args = ap.parse_args()
    if args.only != "base":
        raise SystemExit("only --only base is supported")
    result = capture_base_baseline(Path(args.out))
    for key in ("identity_pass", "intrusion", "false_denial", "tool_stop"):
        print(f"{key}: {result[key]:.3f}")


if __name__ == "__main__":
    main()