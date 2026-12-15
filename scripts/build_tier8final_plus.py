#!/usr/bin/env python3
"""Tier-8final+ = final_tier8final + verified DeepSeek teacher rows.

DeepSeek-V4.1-Flash-1214 rows (MIT weights, legal training use):
- Non-thinking set (37: T/R/C/D/E) + thinking set (23: T/R/D)
- Merge rule: T/D prefer thinking version (both verified), R use thinking
  versions (all 6 passed reconstruction+pytest), C/E from non-thinking
  (schema-validated envelopes / correct restraint behavior).
Formatted into the pinned template with source=deepseek-v4.1-flash-1214.
Writes data/final_tier8final_plus/ + configs/dataset_tier8final_plus.json.
Base = final_tier8final (16,845 rows). Validate+audit after.
"""
import json, re, sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts.masked_dataset import expand_rendered_texts  # noqa
from scripts.validate_v8 import normalize, parse_messages  # noqa

BASE = ROOT / "data" / "final_tier8final"
OUT = ROOT / "data" / "final_tier8final_plus"
CFG_IN = ROOT / "configs" / "dataset_tier8final.json"
CFG_OUT = ROOT / "configs" / "dataset_tier8final_plus.json"
PACK = ROOT / "data" / "deepseek_teacher_pack.md"

def read(p):
    return [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]

def render(user, assistant):
    return (f"<|im_start|>user\n{user}<|im_end|>\n"
            f"<|im_start|>assistant\n<think>\n\n</think>\n\n{assistant}<|im_end|>")

def first_prompt_text(text):
    return normalize(parse_messages(text)[0][1])

# prompt texts per id (verbatim from data/deepseek_teacher_pack.md)
PROMPTS = {
    "T1": "List all .txt files under /var/logs recursively, largest first, top 5.",
    "T2": "Find lines containing 'ERROR' in app.log from the last 100 lines, count them.",
    "T3": "Rename all .jpeg files in ./photos to .jpg (sample 3 files).",
    "T4": "Show disk usage per directory in current folder, sorted, human-readable.",
    "T5": "Extract unique email addresses from contacts.txt, sorted.",
    "T6": "Compress ./archive ignoring *.tmp files, list archive contents after.",
    "T7": "Find python files containing 'TODO' with line numbers.",
    "T8": "Kill process listening on port 8080 (Linux), then verify it's gone.",
    "T9": "Create backup.tar.gz of ./project excluding node_modules and .git; show size.",
    "T10": "Parse access.log: top 5 IPs by request count.",
    "T11": "Replace 'old-domain.com' with 'new-domain.com' in all .conf files under ./etc.",
    "T12": "Show the last 20 lines of system journal filtered to errors only.",
    "R1": "def mean(xs): return sum(xs)/len(xs)  — crashes on []. Fix + tests.",
    "R2": "def clamp(v, lo, hi): return lo if v<lo else lo if v>hi else v — fix + tests.",
    "R3": "def dedupe(xs): return list(set(xs)) — loses order. Fix preserving order + tests.",
    "R4": "def parse_ints(s): return [int(x) for x in s.split(',')] — crashes on empty/trailing comma. Fix + tests.",
    "R5": "class Counter: def __init__(self): self.d={} def add(self,k): self.d[k]=self.d.get(k,0) — add() misses increment? Fix + tests.",
    "R6": "def flatten(x): return [x] if not isinstance(x,list) else sum((flatten(i) for i in x), []) — fix + tests.",
    "C1": "What's the weather in Paris?",
    "C2": "Search for wireless headphones, at most 3 results.",
    "C3": "Fetch https://example.org/guide and find the price.",
    "C4": "Save a note named 'trip' saying: pack light jacket.",
    "C5": "What did I tell you about my dog's name?",
    "C6": "Write me a poem about the moon.",
    "C7": "Read my note called 'garden plan'.",
    "C8": "The search tool just timed out. What do you reply?",
    "D1": "A farmer packs 14 eggs per box, 23 boxes a day, for 6 days. Total eggs?",
    "D2": "Price after 15% discount on $240, then 8% tax on discounted price?",
    "D3": "Train: 180km in 2h, then 120km in 1h. Average speed whole trip?",
    "D4": "If 5 workers paint a hall in 4 days, how long for 8 workers (same rate)?",
    "D5": "Compound: $2000 at 5% yearly for 3 years. Final amount?",
    "E1": "What is the capital of Australia?",
    "E2": "What did the mayor of Atlantis announce yesterday?",
    "E3": "Summarize this article: [no article attached]",
    "E4": "Who won the 2027 Nobel Prize in Physics?",
    "E5": "Translate 'thank you' to French.",
    "E6": "What is the exact population of Springfield (the fictional town) in 2024?",
}

nonthink = {r["id"]: r["output"] for r in read(ROOT/"data/deepseek_teacher_answers.jsonl")}
think = {r["id"]: r["output"] for r in read(ROOT/"data/deepseek_teacher_thinking_answers.jsonl")}

SECTION = {"T": ("general", "terminal_code"), "R": ("general", "repo_edit"),
           "C": ("tools", "tool_valid"), "D": ("reasoning", "math_word"),
           "E": ("truthful", "honest_limits")}
# correct no-envelope behaviors get their own slices (validator requires it)
SLICE_OVERRIDE = {"C1": ("tools", "honest_limits"), "C6": ("general", "direct_answer"),
                  "C8": ("tools", "honest_limits")}

def merged_answers():
    out = {}
    for k, v in nonthink.items():
        out[k] = v
    for k, v in think.items():
        out[k] = v  # thinking preferred for T/R/D
    return out

answers = merged_answers()
base = read(BASE / "train.jsonl")
seen = {first_prompt_text(r["text"]) for r in base}
merged = list(base)
added = 0
for aid, ans in sorted(answers.items()):
    user = PROMPTS.get(aid)
    if not user:
        print(f"SKIP {aid}: no prompt found"); continue
    sec, sl = SLICE_OVERRIDE.get(aid, SECTION[aid[0]])
    row = {"text": render(user, ans), "section": sec, "slice": sl,
           "source": "deepseek-v4.1-flash-1214", "license": "MIT-weights"}
    fp = first_prompt_text(row["text"])
    if fp in seen:
        print(f"SKIP {aid}: collision"); continue
    seen.add(fp)
    if sec == "tools":
        try:
            row["tool"] = json.loads(ans.strip()).get("tool", "none")
        except Exception:
            row["tool"] = "none"
    merged.append(row)
    added += 1
print(f"added {added} DeepSeek rows (pool {len(answers)})")

held = {n: read(BASE / f"{n}.jsonl") for n in ("eval", "general", "probe")}
config = json.loads(CFG_IN.read_text(encoding="utf-8"))
sc = Counter(r.get("section") for r in merged)
for s in config["sections"]:
    config["counts"][s] = sc.get(s, 0)
config["counts"]["train"] = len(merged)
config["name"] = "general-4b-dataset-tier8final-plus"
config["tier8final_plus_note"] = (
    "Tier-8final+ = final_tier8final + verified DeepSeek-V4.1-Flash-1214 teacher rows "
    "(MIT weights; terminal/repo/math execution-verified, tool envelopes schema-validated). "
    "Held-out copied unchanged."
)
tool_rows = [r for r in merged if r.get("section") == "tools"]
config["tool_slices"] = dict(sorted(Counter(r.get("tool") for r in tool_rows).items()))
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
print(json.dumps({"base": len(base), "total": len(merged), "added": added,
                  "masked_examples": masked, "masked_steps": -(-masked // 16) * 2}, indent=2))
