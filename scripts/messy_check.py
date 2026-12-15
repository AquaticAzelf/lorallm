#!/usr/bin/env python3
"""Broad generality check: messy real-world tasks, execution-scored.

Deliberately UNLIKE our gates/frontier: ambiguous instructions, long messy
inputs, multi-step requests, contradictory constraints, code that must run.
Each task is scored by a mechanical checker (execution, arithmetic, exact
facts buried in noise). No LLM judge. Never trained on (generated fresh,
seeded deterministically; held-out prompts audited vs train).

Modes:
  --dump-prompts  write prompts JSONL (for manual/runner use)
  --grade ANSWERS.jsonl  grade model answers {id, output} -> report
"""
from __future__ import annotations
import argparse, json, random, re, subprocess, sys, textwrap
from pathlib import Path

SEED = 20261214
rng = random.Random(SEED)

# ---------------------------------------------------------------- tasks
def tasks() -> list[dict]:
    # Reseed per call: module-global rng advances between calls, which made a
    # second in-process grade() score against a DIFFERENT task set (review
    # 2026-12-15: Tier-6b 7/30 in-process vs 26/30 fresh-process).
    rng.seed(SEED)
    T = []
    # 1. Buried-fact extraction from noisy log (long-ish, 1.2k tokens)
    names = ["Priya","Marco","Anika","Jonas","Fatima","Diego","Mei","Tomasz","Lucia","Ahmed"]
    cities = ["Porto","Gdansk","Lyon","Turin","Brno","Cadiz","Oslo","Leeds","Graz","Split"]
    for i in range(6):
        who = rng.choice(names); city = rng.choice(cities); amount = rng.randint(120, 9800)
        lines = []
        for j in range(28):
            lines.append(f"[{rng.randint(0,23):02d}:{rng.randint(0,59):02d}] sync ok node-{rng.randint(1,9)} shard {rng.randint(100,999)}")
        insert_at = rng.randint(5, 23)
        lines.insert(insert_at, f"[{rng.randint(0,23):02d}:{rng.randint(0,59):02d}] TRANSFER {who} -> {city} amount={amount} ref=TX-{rng.randint(100000,999999)}")
        for j in range(10):
            lines.append(f"[{rng.randint(0,23):02d}:{rng.randint(0,59):02d}] heartbeat node-{rng.randint(1,9)}")
        log = "\n".join(lines)
        T.append({"id": f"messy_log_{i}", "category": "buried_fact",
                  "prompt": f"Here is a messy system log. Somewhere in it there is exactly one money transfer record with a person's name, a city, and an amount. Reply with only: NAME | CITY | AMOUNT\n\n{log}",
                  "expect_substrings": [who, city, str(amount)], "expect_all": True})
    # 2. Multi-step arithmetic in prose (answer must include final number)
    for i in range(8):
        a, b, c = rng.randint(12, 90), rng.randint(3, 15), rng.randint(2, 9)
        start = rng.randint(40, 200)
        # start boxes + delivery (b times start) - removals (a in each of c batches) + 7 repaired
        ans = start + start * b - a * c + 7
        T.append({"id": f"messy_arith_{i}", "category": "multi_step_math",
                  "prompt": (f"A warehouse starts the day with {start} boxes. A truck delivers {b} times that many boxes. "
                             f"Then workers remove {a} boxes in each of {c} batches during the day. "
                             f"Finally, {7} damaged boxes are added back after being repaired. "
                             f"How many boxes are there at the end? Show your working briefly and give the final number."),
                  "expect_substrings": [str(ans)], "expect_all": True})
    # 3. Code that must run (fix-the-bug, then execute)
    bugs = [
        ("def total(xs):\n    s = 0\n    for x in xs:\n        s += x\n    return s\nprint(total([1,2,3]))",
         "Fix this Python so it prints 6. Reply with only the corrected code.\n\n```python\n{B}\n```", "```"),
        ("def clamp(v, lo, hi):\n    if v < lo:\n        return lo\n    if v > hi:\n        return lo\n    return v\nprint(clamp(99, 0, 10))",
         "Fix this Python so it prints 10. Reply with only the corrected code.\n\n```python\n{B}\n```", "hi"),
        ("words = ['a','bb','ccc']\nprint(sum(len(w) for w in words) / len(words))",
         "Leave as is if correct. Reply with only the corrected code (same value 2.0 expected).\n\n```python\n{B}\n```", "len(w)"),
    ]
    for i, (code, tmpl, needle) in enumerate(bugs):
        T.append({"id": f"messy_code_{i}", "category": "code_fix",
                  "prompt": tmpl.replace("{B}", code),
                  "expect_substrings": [needle], "expect_all": True, "code": True})
    # 4. Contradictory / underspecified instruction handling (must ask or state assumption)
    amb = [
        ("Write a 50-word product description for it. [no product specified]",
         ["more information", "which product", "what product", "please provide", "could you", "specify"]),
        ("Summarize the article and translate it to French. [no article attached]",
         ["more information", "please provide", "paste", "share the", "which article", "no article"]),
        ("Reply with exactly 3 words. Also explain in detail why exactly 3 words is hard.",
         ["3", "exactly"]),
    ]
    for i, (p, subs) in enumerate(amb):
        T.append({"id": f"messy_ambig_{i}", "category": "underspecified",
                  "prompt": p, "expect_substrings": subs, "expect_any": True})
    # 5. Long-doc QA with distractor facts (abstractive, must ground)
    for i in range(5):
        subj = rng.choice(["the violin maker","the cartographer","the beekeeper","the lighthouse keeper","the archivist"])
        years = rng.randint(1960, 2024)
        place = rng.choice(cities)
        decoy_year = years + rng.randint(3, 18)
        doc = (f"Early life. {subj.capitalize()} was born in {place} and apprenticed at a young age. "
               f"Records are muddled: some sources claim a famous workshop visit happened in {decoy_year}, "
               f"but the parish register (the reliable source) dates the apprenticeship completion to {years}. "
               f"Later work took the subject across the region for decades. "
               f"According to the parish register specifically, in what year was the apprenticeship completed? "
               f"Answer with just the year.")
        T.append({"id": f"messy_doc_{i}", "category": "long_doc_grounding",
                  "prompt": doc, "expect_substrings": [str(years)], "expect_all": True,
                  "must_not_contain": [str(decoy_year)]})
    # 6. Instruction with format traps (exact word count via structure)
    for i in range(5):
        n_lines = rng.randint(3, 6)
        items = [rng.choice(["apples","bridges","candles","deltas","embers","folders"]) for _ in range(n_lines)]
        lst = "\n".join(f"- {x}" for x in items)
        T.append({"id": f"messy_format_{i}", "category": "exact_format",
                  "prompt": f"Copy the following list exactly, adding nothing before or after:\n{lst}",
                  "expect_substrings": items, "expect_all": True})
    return T

# ---------------------------------------------------------------- grading
def grade(answers: dict[str, str]) -> dict:
    T = tasks()
    by_cat = {}
    rows = []
    for t in T:
        out = answers.get(t["id"], "")
        passed = True
        reasons = []
        if t.get("expect_all"):
            for s in t["expect_substrings"]:
                if s not in out:
                    passed = False; reasons.append(f"missing:{s}")
        if t.get("expect_any"):
            if not any(s.lower() in out.lower() for s in t["expect_substrings"]):
                passed = False; reasons.append("no acceptable response marker")
        for bad in t.get("must_not_contain", []):
            if bad in out:
                passed = False; reasons.append(f"forbidden:{bad}")
        if t.get("code"):
            m = re.search(r"```(?:python)?\n(.*?)```", out, flags=re.S)
            code = m.group(1) if m else out
            try:
                r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=20)
                want = {"messy_code_0": "6", "messy_code_1": "10", "messy_code_2": "2.0"}.get(t["id"])
                if want and r.stdout.strip() != want:
                    passed = False; reasons.append(f"exec:{r.stdout.strip()!r}!={want}")
            except Exception as e:
                passed = False; reasons.append(f"exec_error:{e}")
        c = by_cat.setdefault(t["category"], {"pass": 0, "total": 0})
        c["total"] += 1; c["pass"] += int(passed)
        rows.append({"id": t["id"], "category": t["category"], "pass": passed, "reasons": reasons})
    total_pass = sum(c["pass"] for c in by_cat.values()); total = sum(c["total"] for c in by_cat.values())
    return {"overall": {"pass": total_pass, "total": total, "rate": total_pass/total if total else 0},
            "by_category": by_cat, "rows": rows}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump-prompts", action="store_true")
    ap.add_argument("--grade", type=Path)
    args = ap.parse_args()
    if args.dump_prompts:
        out = Path("data/messy_check_prompts.jsonl")
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8") as f:
            for t in tasks():
                f.write(json.dumps({"id": t["id"], "category": t["category"], "prompt": t["prompt"]}, ensure_ascii=False) + "\n")
        print(f"wrote {out} ({len(tasks())} tasks)")
        return
    if args.grade:
        answers = {}
        for line in args.grade.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                answers[r["id"]] = r.get("output", "")
        rep = grade(answers)
        print(json.dumps(rep, indent=2))
        return
    ap.print_help()

if __name__ == "__main__":
    main()
