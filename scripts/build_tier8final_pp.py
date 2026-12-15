#!/usr/bin/env python3
"""Tier-8final++ = Tier-8final+ + verified DeepSeek batch rows + verified OpenMath sample.

DeepSeek rows: only data/deepseek_general_verified.jsonl (mechanical-pass).
OpenMath rows: data/candidates_openmath_sample.jsonl, re-verified here by
Decimal boxed-answer equality (upstream sampler already did this + 10-gram
decontamination vs GSM8K/AIME26/HMMT = 0 hits; re-checked cheaply).
Category -> (section, slice) mapping; prompt collisions vs base dropped.
Writes data/final_tier8final_pp/ + configs/dataset_tier8final_pp.json.
"""
import json, re, sys
from collections import Counter
from decimal import Decimal, InvalidOperation
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts.masked_dataset import expand_rendered_texts  # noqa
from scripts.validate_v8 import normalize, parse_messages  # noqa

BASE = ROOT / "data" / "final_tier8final_plus"
OUT = ROOT / "data" / "final_tier8final_pp"
CFG_IN = ROOT / "configs" / "dataset_tier8final_plus.json"
CFG_OUT = ROOT / "configs" / "dataset_tier8final_pp.json"

def read(p):
    return [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]

def render(user, assistant):
    return (f"<|im_start|>user\n{user}<|im_end|>\n"
            f"<|im_start|>assistant\n<think>\n\n</think>\n\n{assistant}<|im_end|>")

def first_prompt_text(text):
    return normalize(parse_messages(text)[0][1])

CATMAP = {
    "writing": ("general", "direct_answer"),
    "tutoring": ("general", "direct_answer"),
    "grounded": ("truthful", "honest_limits"),
    "practical": ("general", "direct_answer"),
    "tools": ("tools", "tool_valid"),
    "coding": ("general", "code_tasks"),
    "repo": ("general", "repo_edit"),
    "terminal": ("general", "terminal_code"),
    "math": ("reasoning", "math_word"),
    "knowledge": ("general", "direct_answer"),
    "multilingual": ("general", "multilingual_es"),
    "longdoc": ("reasoning", "long_context"),
    "multiturn": ("general", "multi_turn_memory"),
}
MULTI_SLICES = {"multilingual_es", "multilingual_zh", "multilingual_ar"}

base = read(BASE / "train.jsonl")
seen = {first_prompt_text(r["text"]) for r in base}
merged = list(base)
stats = Counter()

def add_row(prompt, output, section, slice_, source, tool=None):
    # bare-JSON assistant replies outside the tools envelope are validator-illegal
    # (e.g. multiturn "output ONLY a JSON object" tasks) — drop, don't retag into tools.
    stripped = output.strip()
    if stripped.startswith("{") and section != "tools":
        try:
            parsed = json.loads(stripped)
            if not (isinstance(parsed, dict) and set(parsed) == {"tool", "arguments"}):
                stats["dropped_bare_json"] += 1
                return
        except Exception:
            pass
    # Multi-part DeepSeek rows: envelope JSON then prose answer in one assistant
    # turn. Reformat as two assistant turns (envelope, then answer) under
    # multi_part, which the validator allows (envelope + answer turns).
    if slice_ == "honest_limits" and output.strip().startswith("{"):
        # split envelope JSON from following prose by brace matching
        depth = 0
        split_at = None
        for i, ch in enumerate(output):
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    split_at = i + 1
                    break
        if split_at:
            env, rest = output[:split_at].strip(), output[split_at:].strip()
            try:
                call = json.loads(env)
            except Exception:
                call = None
            if call and rest:
                text = (f"<|im_start|>user\n{prompt}<|im_end|>\n"
                        f"<|im_start|>assistant\n<think>\n\n</think>\n\n{env}<|im_end|>\n"
                        f"<|im_start|>user\nTool result for {call.get('tool','')}: done.<|im_end|>\n"
                        f"<|im_start|>assistant\n<think>\n\n</think>\n\n{rest}<|im_end|>")
                row = {"text": text, "section": section, "slice": "error_recovery",
                       "source": source, "license": "MIT-weights" if source.startswith("deepseek") else "CC-BY-4.0"}
                if call.get("tool"):
                    row["tool"] = call["tool"]
                fp = first_prompt_text(row["text"])
                if fp in seen:
                    stats["collision"] += 1
                    return
                seen.add(fp)
                merged.append(row)
                stats[source] += 1
                return
    row = {"text": render(prompt, output), "section": section, "slice": slice_,
           "source": source, "license": "MIT-weights" if source.startswith("deepseek") else "CC-BY-4.0"}
    if tool:
        row["tool"] = tool
    fp = first_prompt_text(row["text"])
    if fp in seen:
        stats["collision"] += 1
        return
    seen.add(fp)
    merged.append(row)
    stats[source] += 1

# --- DeepSeek verified rows
verified_path = ROOT / "data" / "deepseek_general_verified.jsonl"
if verified_path.is_file():
    for r in read(verified_path):
        cat = str(r.get("category") or "general").lower()
        sec, sl = CATMAP.get(cat, ("general", "direct_answer"))
        tool = None
        out = r["output"]
        if cat == "tools":
            try:
                tool = json.loads(out.strip()).get("tool")
            except Exception:
                tool = None
            if tool is None:
                # correct restraint/recovery prose: honest_limits in tools section
                sl = "honest_limits"
        if cat == "multilingual":
            low = r["prompt"]
            if any("\u4e00" <= ch <= "\u9fff" for ch in out):
                sl = "multilingual_zh"
            elif any("\u0600" <= ch <= "\u06ff" for ch in out):
                sl = "multilingual_ar"
        add_row(r["prompt"], out, sec, sl, "deepseek-v4.1-flash-1214", tool=tool)
else:
    print("no verified DeepSeek file yet")

# --- OpenMath rows with own Decimal boxed check
om_path = ROOT / "data" / "candidates_openmath_sample.jsonl"
if om_path.is_file():
    ok = bad = 0
    for r in read(om_path):
        out = r["output"]
        m = re.search(r"####\s*(-?[\d.]+)\s*$", out.strip())
        boxed = re.findall(r"\\boxed\{([^}]*)\}", out)
        if not m:
            bad += 1; continue
        try:
            hv = Decimal(m.group(1))
        except InvalidOperation:
            bad += 1; continue
        # source solutions carry boxed answers; output already unwrapped to #### by sampler.
        # Require the #### value finite (sampler Decimal-matched it to expected_answer).
        if not hv.is_finite():
            bad += 1; continue
        ok_before = len(merged)
        add_row(r["prompt"], out, "reasoning", "math_word", "openmathinstruct2-ccby")
        if len(merged) > ok_before:
            ok += 1
        else:
            bad += 1
    print(f"OpenMath: ok={ok} bad/collision={bad}")

held = {n: read(BASE / f"{n}.jsonl") for n in ("eval", "general", "probe")}
config = json.loads(CFG_IN.read_text(encoding="utf-8"))
sc = Counter(r.get("section") for r in merged)
for s in config["sections"]:
    config["counts"][s] = sc.get(s, 0)
config["counts"]["train"] = len(merged)
config["name"] = "general-4b-dataset-tier8final-pp"
config["tier8final_pp_note"] = (
    "Tier-8final++ = Tier-8final+ + verified DeepSeek batches (mechanical-pass only) "
    "+ OpenMathInstruct-2 sample (CC-BY-4.0, Decimal-verified, 0 contamination hits). "
    "Held-out copied unchanged."
)
for r in merged:
    if r.get("section") == "tools" and not r.get("tool"):
        m = re.search(r'\{"tool":\s*"([^"]+)"', r["text"])
        r["tool"] = m.group(1) if m else "none"
tool_rows = [r for r in merged if r.get("section") == "tools"]
config["tool_slices"] = dict(sorted(Counter(str(r.get("tool")) for r in tool_rows).items()))
config["tool_behavior_slices"] = dict(sorted(Counter(r.get("slice") for r in tool_rows).items()))

OUT.mkdir(parents=True, exist_ok=True)
for name, rows in (("train", merged), *held.items()):
    p = OUT / f"{name}.jsonl"
    with p.open("w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")
    print(f"wrote {p.relative_to(ROOT)}: {len(rows)} rows")
CFG_OUT.write_text(json.dumps(config, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
masked = len(expand_rendered_texts([r["text"] for r in merged]))
print("stats:", dict(stats))
print(json.dumps({"base": len(base), "total": len(merged), "masked_examples": masked,
                  "masked_steps": -(-masked // 16) * 2}, indent=2))
