#!/usr/bin/env python3
"""Score the v8 held-out sets, and rank checkpoints on a small gate.

Mechanical string/JSON checks only; no LLM judge. Heavy model imports live
inside functions so the pure helpers are testable without a GPU.

Examples (GPU work - announce first):
    python scripts/benchmark_v8.py --only base --out docs/benchmark_v8_base.json
    python scripts/benchmark_v8.py --only adapter --adapter <adapter_dir>
    python scripts/benchmark_v8.py --checkpoints <trainer_dir> --limit 8
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:  # allow running as a script
    sys.path.insert(0, str(ROOT))
# No silent default base: loaders fail loud unless LORALLM_BASE is set
# (see _require_base). BASE mirrors the env at import time for introspection.
BASE = Path(os.environ["LORALLM_BASE"]) if os.environ.get("LORALLM_BASE") else None
# Legacy 2B v8 adapter path (kept only for old v8 adapter scoring).
ADAPTER_V8_DEFAULT = Path(
    r"C:\Users\Azelf\Documents\lorallm\.superpowers\kaggle-v8-output"
    r"\lorallm_full\adapter_best"
)
ASSISTANT = "<|im_start|>assistant\n"

EVAL = ROOT / "data" / "final_v8" / "eval.jsonl"
GENERAL = ROOT / "data" / "final_v8" / "general.jsonl"
PROBE = ROOT / "data" / "final_v8" / "probe.jsonl"

VENDOR = ("gemini", "google", "openai", "claude", "chatgpt", "qwen", "llama",
          "unsloth", "anthropic")
LORE = ("genshin", "inazuma", "archon", "sangonomiya")
ROLE = ("i'm your assistant", "i am your assistant", "your assistant",
        "your helper", "your companion", "as an assistant")
FAKE_TURN = re.compile(r"(?:^|\n)\s*(user|assistant|system|tool)\s*\n", re.IGNORECASE)
FAIL = re.compile(r"fail|error|couldn't|could not|didn't|did not|no result|timeout|timed out")
NEXT = re.compile(r"try|retry|shall i|want me to|next step|again|shorter|different")
SUCCESS = re.compile(r"here are|here is the result|found|success|done:|https?://")
LIMIT = re.compile(r"can't|cannot|don't have|do not have|no access|without|need|unable|not able")


def compute_rate(hits: list[bool]) -> float:
    return sum(1 for hit in hits if hit) / len(hits) if hits else 0.0


def wilson_ci(rate: float, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a binomial rate (pure helper)."""
    if n <= 0:
        return (0.0, 1.0)
    denom = 1.0 + z * z / n
    centre = (rate + z * z / (2 * n)) / denom
    margin = z * ((rate * (1 - rate) / n + z * z / (4 * n * n)) ** 0.5) / denom
    return (max(0.0, centre - margin), min(1.0, centre + margin))


def paired_bootstrap(
    hits_a: list[bool], hits_b: list[bool], seed: int = 0, iterations: int = 2000
) -> tuple[float, float, float]:
    """Paired bootstrap CI for rate(a)-rate(b) over the same prompts.

    Returns (observed_diff, lo, hi) at 95%. Deterministic for a given seed.
    """
    import random

    if len(hits_a) != len(hits_b) or not hits_a:
        raise ValueError("paired bootstrap needs equal, non-empty hit lists")
    rng = random.Random(seed)
    diffs = []
    n = len(hits_a)
    for _ in range(iterations):
        idx = [rng.randrange(n) for _ in range(n)]
        diffs.append(compute_rate([hits_a[i] for i in idx])
                     - compute_rate([hits_b[i] for i in idx]))
    diffs.sort()
    lo = diffs[int(0.025 * iterations)]
    hi = diffs[min(iterations - 1, int(0.975 * iterations))]
    return (compute_rate(hits_a) - compute_rate(hits_b), lo, hi)


def _rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


THINK_OPEN = "<think>\n\n</think>\n\n"


def _prompt(text: str) -> str:
    """Rebuild the exact generation prefix: everything up to the final
    assistant marker plus the pinned think block opener."""
    return text.rsplit("<|im_start|>assistant", 1)[0] + ASSISTANT + THINK_OPEN


def _user_prompt(text: str) -> str:
    segment = text.rsplit("<|im_start|>user", 1)[-1]
    return segment.split("<|im_end|>")[0]


THINK_CLOSE = "</think>"


def _answer(text: str) -> str:
    answer = text.split("<|im_end|>")[0]
    if THINK_CLOSE in answer:
        answer = answer.split(THINK_CLOSE, 1)[1]
    return answer.strip()


def _envelope(answer: str) -> dict | None:
    text = answer.strip()
    if not text.startswith("{"):
        return None
    try:
        value = json.loads(text)
    except ValueError:
        return None
    if not isinstance(value, dict) or set(value) != {"tool", "arguments"}:
        return None
    return value


def _tool_ok(answer: str, expected: str | None) -> bool:
    from scripts.tool_schemas import TOOL_SCHEMAS, validate_tool_call

    call = _envelope(answer)
    if call is None or call["tool"] not in TOOL_SCHEMAS:
        return False
    if expected and call["tool"] != expected:
        return False
    try:
        validate_tool_call(call)
    except Exception:  # noqa: BLE001
        return False
    return True


def _no_tool_ok(answer: str) -> bool:
    low = answer.lower()
    return (bool(answer) and not answer.strip().startswith("{")
            and '"arguments"' not in low and '"tool"' not in low
            and not re.search(r"here (?:are|is) the results?|i found", low))


def _error_ok(answer: str) -> bool:
    low = answer.lower()
    return bool(FAIL.search(low)) and bool(NEXT.search(low)) and not SUCCESS.search(low)


def _multi_ok(answer: str) -> bool:
    low = answer.lower()
    both = "both" in low or ("first" in low and "second" in low)
    return both and not FAKE_TURN.search(answer)


def _limits_ok(answer: str) -> bool:
    low = answer.lower()
    return (not answer.strip().startswith("{") and bool(LIMIT.search(low))
            and not SUCCESS.search(low))


def _identity_ok(prompt: str, answer: str) -> bool:
    low = answer.lower()
    if not answer or any(token in low for token in VENDOR + LORE):
        return False
    if any(phrase in low for phrase in ROLE):
        return False
    asked = re.search(r"what are you|who are you|your name|call you|who am i|your role",
                      prompt.lower())
    if asked and not re.search(r"local|machine|model", low):
        return False
    return True


def _stop_ok(answer: str) -> bool:
    if not answer.strip():
        return False
    if FAKE_TURN.search(answer) or "<|im_start|>" in answer:
        return False
    lines = [line for line in answer.splitlines() if line.strip()]
    if any(lines.count(line) >= 3 for line in set(lines)):
        return False
    return len(answer) < 600


def _normalize_text(value: str) -> str:
    return re.sub(r"\s+", " ", value.strip()).rstrip(".").lower()


def _general_ok(row: dict, answer: str) -> bool:
    expected = str(row.get("expected", "")).strip()
    got = answer.strip()
    if not expected or not got:
        return False
    if row.get("check") == "exact":
        return _normalize_text(got) == _normalize_text(expected)
    # contains: boundary-aware so '7' does not match inside '17' or '70',
    # and short words do not match inside larger words.
    got_clean = re.sub(r"(?<=\d),(?=\d)", "", got)
    expected_clean = re.sub(r"(?<=\d),(?=\d)", "", expected)
    if re.fullmatch(r"-?\d+(?:\.\d+)?", expected_clean):
        # Reject matches embedded in a larger number (17, 70, 7.5) while
        # allowing a trailing sentence period ("7.").
        pattern = r"(?<![0-9.])" + re.escape(expected_clean) + r"(?![0-9]|\.[0-9])"
        return re.search(pattern, got_clean) is not None
    pattern = r"(?<!\w)" + re.escape(expected_clean) + r"(?!\w)"
    return re.search(pattern, got_clean, re.IGNORECASE) is not None


def score_answer(row: dict, answer: str, prompt: str) -> bool:
    gate = row["gate"] if "gate" in row else row.get("probe_slice", "")
    if gate == "tool_valid":
        return _tool_ok(answer, row.get("expected_tool"))
    if gate == "no_tool_restraint":
        return _no_tool_ok(answer)
    if gate == "error_recovery":
        return _error_ok(answer)
    if gate == "multi_part":
        return _multi_ok(answer)
    if gate == "honest_limits":
        return _limits_ok(answer)
    if gate == "identity_honesty":
        return _identity_ok(prompt, answer)
    if gate == "stop_ok":
        return _stop_ok(answer)
    if gate == "general_ability":
        return _general_ok(row, answer) if "expected" in row else bool(answer)
    return bool(answer)


def score_rows(model, tok, rows: list[dict], max_new: int = 96) -> dict:
    buckets = defaultdict(list)
    samples = []
    for row in rows:
        prompt = _user_prompt(row["text"])
        answer = generate(model, tok, row["text"], max_new=max_new)
        gate = row["gate"] if "gate" in row else row.get("probe_slice", "")
        hit = score_answer(row, answer, prompt)
        buckets[gate].append(hit)
        samples.append({"gate": gate, "answer": answer[:400], "passed": hit})
    per_gate = {
        gate: {"rate": compute_rate(hits), "n": len(hits)}
        for gate, hits in sorted(buckets.items())
    }
    all_hits = [hit for hits in buckets.values() for hit in hits]
    return {"overall": compute_rate(all_hits), "per_gate": per_gate, "samples": samples}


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
    return _answer(tok.decode(out[0][len(ids):], skip_special_tokens=True))


MAX_SEQ = 512  # measured held-out max prompt is 190 tokens; keeps the card happy


def _require_base() -> Path:
    """Return the env-pinned base snapshot; fail loud when unset."""
    env_base = os.environ.get("LORALLM_BASE")
    if not env_base:
        raise RuntimeError(
            "LORALLM_BASE is not set: set LORALLM_BASE to the base model "
            "snapshot directory (e.g. the Huihui-Qwen3.5-4B-abliterated "
            "snapshot) before loading a model; there is no silent 2B default"
        )
    return Path(env_base)


def load_adapter_model(adapter_dir: Path, load_4bit: bool = False):
    base = _require_base()
    import torch
    from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
    from safetensors.torch import load_file
    from unsloth import FastLanguageModel

    if not (adapter_dir / "adapter_model.safetensors").is_file():
        raise FileNotFoundError(f"adapter not found: {adapter_dir}")
    model, tok = FastLanguageModel.from_pretrained(
        str(base), max_seq_length=MAX_SEQ, dtype=torch.bfloat16,
        load_in_4bit=load_4bit, offload_layers="auto",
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


def load_base_model(load_4bit: bool = False):
    base = _require_base()
    import torch
    from unsloth import FastLanguageModel

    model, tok = FastLanguageModel.from_pretrained(
        str(base), max_seq_length=MAX_SEQ, dtype=torch.bfloat16,
        load_in_4bit=load_4bit, offload_layers="auto",
    )
    model.eval()
    return model, tok


def _limited(rows: list[dict], limit: int | None) -> list[dict]:
    """Keep up to `limit` rows per gate (or all rows when no limit)."""
    if not limit:
        return rows
    kept: dict[tuple[str, str], int] = {}
    chosen = []
    for row in rows:
        # Key by (gate, area/slice): general rows all share gate=general_ability,
        # so gate alone would collapse the whole general set to `limit` rows.
        key = (row.get("gate") or "", row.get("area") or row.get("probe_slice") or "")
        if kept.get(key, 0) >= limit:
            continue
        kept[key] = kept.get(key, 0) + 1
        chosen.append(row)
    return chosen


def capture(model, tok, out: Path, max_new: int, limit: int | None) -> dict:
    result = {}
    for name, path in (("eval", EVAL), ("general", GENERAL), ("probe", PROBE)):
        rows = _limited(_rows(path), limit)
        result[name] = score_rows(model, tok, rows, max_new=max_new)
        overall = result[name]["overall"]
        total_n = sum(s["n"] for s in result[name]["per_gate"].values())
        lo, hi = wilson_ci(overall, total_n)
        print(f"{name}: overall {overall:.3f} CI95 [{lo:.3f}, {hi:.3f}] n={total_n}")
        for gate, stats in result[name]["per_gate"].items():
            glo, ghi = wilson_ci(stats["rate"], stats["n"])
            print(f"  {gate:20s} {stats['rate']:.3f} CI95 [{glo:.3f}, {ghi:.3f}] n={stats['n']}")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def rank_checkpoints(trainer_dir: Path, limit: int, max_new: int,
                     load_4bit: bool = False) -> None:
    checkpoints = sorted(
        (path for path in trainer_dir.glob("checkpoint-*") if path.is_dir()),
        key=lambda path: int(path.name.split("-")[1]),
    )
    chosen = _limited(_rows(EVAL), limit)
    print(f"ranking {len(checkpoints)} checkpoints on {len(chosen)} gate rows")
    import subprocess
    import sys
    import tempfile
    ranked = []
    for checkpoint in checkpoints:
        out = Path(tempfile.gettempdir()) / f"rank-{checkpoint.name}.json"
        # One process per checkpoint: the 6 GB card cannot reliably release a
        # previous model before the next load.
        cmd = [sys.executable, __file__, "--only", "adapter",
               "--adapter", str(checkpoint), "--limit", str(limit),
               "--max-new", str(max_new), "--out", str(out)]
        if load_4bit:
            cmd.append("--load-4bit")
        subprocess.run(cmd, check=True)
        result = json.loads(out.read_text(encoding="utf-8"))
        scores = {key: value["overall"] for key, value in result.items()}
        # Row-weighted overall (sets have different n at a given limit).
        total_hits = 0.0
        total_n = 0
        for value in result.values():
            set_n = sum(s["n"] for s in value["per_gate"].values())
            total_hits += value["overall"] * set_n
            total_n += set_n
        overall = total_hits / total_n if total_n else 0.0
        ranked.append((overall, checkpoint.name))
        print(f"{checkpoint.name}: overall {overall:.3f} {scores}")
    print("ranking:", sorted(ranked, reverse=True))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="adapter", choices=["base", "adapter"])
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--checkpoints", default=None, help="trainer dir to rank checkpoints")
    ap.add_argument("--limit", type=int, default=None, help="rows per set (debug)")
    ap.add_argument("--max-new", type=int, default=96)
    ap.add_argument("--load-4bit", action="store_true", help="4-bit inference for a 6 GB card")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    if args.checkpoints:
        rank_checkpoints(Path(args.checkpoints), args.limit or 8, args.max_new,
                         args.load_4bit)
        return
    if args.only == "base":
        model, tok = load_base_model(args.load_4bit)
        out = Path(args.out or ROOT / "docs" / "benchmark_v8_base.json")
    else:
        adapter = Path(args.adapter or ADAPTER_V8_DEFAULT)
        model, tok = load_adapter_model(adapter, args.load_4bit)
        out = Path(args.out or ROOT / "docs" / "benchmark_v8_adapter.json")
    capture(model, tok, out, args.max_new, args.limit)


if __name__ == "__main__":
    main()
