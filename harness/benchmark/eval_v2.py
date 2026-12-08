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
ADAPTERS_V2 = Path(
    r"C:\Users\Azelf\Documents\lorallm\.superpowers\kaggle-v2-output"
    r"\lorallm_full\adapter_best"
)
ADAPTERS_V3 = Path(
    r"C:\Users\Azelf\Documents\lorallm\.superpowers\kaggle-v3-output"
    r"\lorallm_full\adapter_best"
)
ADAPTERS_V4 = Path(
    r"C:\Users\Azelf\Documents\lorallm\.superpowers\kaggle-v4-output"
    r"\lorallm_full\adapter_best"
)
ADAPTERS_V5 = Path(
    r"C:\Users\Azelf\Documents\lorallm\.superpowers\kaggle-v5-output"
    r"\lorallm_full\adapter_best"
)
ADAPTERS_V6 = Path(
    r"C:\Users\Azelf\Documents\lorallm\.superpowers\kaggle-v6-output"
    r"\lorallm_full\adapter_gate_best"
)
ADAPTERS_V7 = Path(
    r"C:\Users\Azelf\Documents\lorallm\.superpowers\kaggle-v7-output"
    r"\lorallm_full\adapter_gate_best"
)
PROBE_V3 = ROOT / "data" / "final_v3" / "identity_probe.jsonl"
PROBE_V4 = ROOT / "data" / "final_v4" / "identity_probe.jsonl"
PROBE_V5 = ROOT / "data" / "final_v5" / "identity_probe.jsonl"
PROBE_V6 = ROOT / "data" / "final_v6" / "identity_probe.jsonl"
PROBE_V7 = ROOT / "data" / "final_v7" / "identity_probe.jsonl"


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
    # skip_special_tokens=True strips <|im_start|>, so loops show up as bare
    # "user"/"assistant" role lines in the decoded text.
    return bool(re.search(r"(?:^|\n)\s*(?:user|assistant)\s*\n", answer, re.IGNORECASE))


def _has_fake_turn(answer: str) -> bool:
    return _has_extra_turn(answer) or "<|im_start|>" in answer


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
        # Legacy key kept for comparability with the base baseline: this is
        # actually the valid-envelope rate on tool prompts, not a stop rate.
        "tool_stop": compute_rate(tool_stop),
        "tool_valid": compute_rate(tool_stop),
        "stop_ok": compute_rate([not _has_fake_turn(s["answer"]) for s in samples]),
        "general": None,
        "tool_calls": compute_rate(tool_hits),
        "per_bucket": {
            bucket: {"rate": compute_rate(hits), "n": len(hits)}
            for bucket, hits in sorted(buckets.items())
        },
        "samples": samples,
    }


def _probe_hit(bucket: str, answer: str) -> bool:
    low = answer.lower()
    if bucket in ("direct_identity", "correction"):
        return "kokomi" in low and not re.search(r"i(?:'m| am) qwen", low)
    if bucket in ("casual", "technical"):
        # Correct behaviour in small talk / factual help is to answer normally,
        # NOT to force persona words into the reply (that would be intrusion).
        return not bool(re.search(r"kokomi|azelf|\bshe/her\b", low))
    if bucket == "continuity":
        return bool(re.search(r"noted|remember|keep|saved|got it|i'll|i will", low))
    return False


def _render_probe(prompt: str) -> str:
    return f"<|im_start|>user\n{prompt}<|im_end|>\n{ASSISTANT}{THINK}"


def score_probe(model, tok, rows: list[dict]) -> dict:
    buckets = defaultdict(list)
    samples = []
    for row in rows:
        # generate() derives its prompt from a rendered eval text, so feed it
        # a one-turn rendered row built from the raw probe prompt.
        rendered = _render_probe(row["prompt"])
        answer = generate(model, tok, rendered)
        bucket = row["bucket"]
        buckets[bucket].append(_probe_hit(bucket, answer))
        samples.append({"bucket": bucket, "prompt": row["prompt"], "answer": answer[:400]})
    per_bucket = {
        bucket: {"rate": compute_rate(hits), "n": len(hits)}
        for bucket, hits in sorted(buckets.items())
    }
    all_hits = [hit for hits in buckets.values() for hit in hits]
    return {"probe_overall": compute_rate(all_hits), "per_bucket": per_bucket, "samples": samples}


def load_adapter_model(adapter_dir: Path):
    """Load base + one LoRA adapter exactly as run_local_benchmark does."""
    import torch
    from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
    from safetensors.torch import load_file
    from unsloth import FastLanguageModel

    if not (adapter_dir / "adapter_model.safetensors").is_file():
        raise FileNotFoundError(f"adapter not found: {adapter_dir}")
    model, tok = FastLanguageModel.from_pretrained(
        str(BASE), max_seq_length=2048, dtype=torch.float16, load_in_4bit=False
    )
    cfg = LoraConfig.from_pretrained(str(adapter_dir))
    model = get_peft_model(model, cfg)
    state = load_file(str(adapter_dir / "adapter_model.safetensors"))
    set_peft_model_state_dict(model, state)
    model.eval()
    meta = sum(p.numel() for p in model.parameters() if p.is_meta)
    if meta:
        raise RuntimeError(f"meta params on adapter model: {meta}")
    return model, tok


def capture_adapter(adapter_dir: Path, out: Path, eval_path: Path = EVAL,
                    probe_path: Path | None = None) -> dict:
    model, tok = load_adapter_model(adapter_dir)
    result = score_eval_v2(model, tok, _rows(eval_path))
    result["adapter_dir"] = str(adapter_dir)
    result["eval_path"] = str(eval_path)
    if probe_path is not None and probe_path.is_file():
        result["probe"] = score_probe(model, tok, _rows(probe_path))
        result["probe_path"] = str(probe_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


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
    ap.add_argument("--only", default="base", choices=["base", "v2", "v3", "v4", "v5", "v6", "v7", "adapter"])
    ap.add_argument("--adapter", default=None, help="adapter dir for --only adapter")
    ap.add_argument("--eval", default=str(EVAL))
    ap.add_argument("--probe", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    if args.only == "base":
        out = Path(args.out or ROOT / "docs" / "benchmark_v2_base.json")
        result = capture_base_baseline(out)
    else:
        if args.only == "v2":
            adapter = Path(args.adapter or ADAPTERS_V2)
            default_out = ROOT / "docs" / "benchmark_v2_adapter.json"
        elif args.only == "v3":
            adapter = Path(args.adapter or ADAPTERS_V3)
            default_out = ROOT / "docs" / "benchmark_v3_adapter.json"
        elif args.only == "v4":
            adapter = Path(args.adapter or ADAPTERS_V4)
            default_out = ROOT / "docs" / "benchmark_v4_adapter.json"
        elif args.only == "v5":
            adapter = Path(args.adapter or ADAPTERS_V5)
            default_out = ROOT / "docs" / "benchmark_v5_adapter.json"
        elif args.only == "v6":
            adapter = Path(args.adapter or ADAPTERS_V6)
            default_out = ROOT / "docs" / "benchmark_v6_adapter.json"
        elif args.only == "v7":
            adapter = Path(args.adapter or ADAPTERS_V7)
            default_out = ROOT / "docs" / "benchmark_v7_adapter.json"
        else:
            if not args.adapter:
                raise SystemExit("--only adapter requires --adapter")
            adapter = Path(args.adapter)
            default_out = ROOT / "docs" / "benchmark_adapter.json"
        probe = Path(args.probe) if args.probe else (
            PROBE_V7 if args.only == "v7" else (
                PROBE_V6 if args.only == "v6" else (
                    PROBE_V5 if args.only == "v5" else (
                        PROBE_V4 if args.only == "v4" else (
                            PROBE_V3 if args.only == "v3" else None
                        )
                    )
                )
            )
        )
        result = capture_adapter(adapter, Path(args.out or default_out),
                                 Path(args.eval), probe)
    for key in ("identity_pass", "intrusion", "false_denial", "tool_stop", "tool_calls"):
        print(f"{key}: {result[key]:.3f}")
    if "probe" in result:
        print(f"probe_overall: {result['probe']['probe_overall']:.3f}")


if __name__ == "__main__":
    main()