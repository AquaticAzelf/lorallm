#!/usr/bin/env python3
"""Bounded streaming sample of nvidia/OpenMathInstruct-2 (train_1M) for Tier-8final++.

CPU/network only. Streams at most --limit rows (default 2500), keeps short
word problems with a single checkable final numeric answer, screens prompts
against GSM8K test + AIME2026/HMMT Feb2026 with a word 10-gram overlap test,
and writes {id,prompt,output,license} rows that PASS every stage.

Verification of the final answer: this dataset has no '####' (0/2500 probed);
every generated_solution ends its answer statement with \\boxed{...}. A row
passes only if the LAST boxed value parses as a single finite number and is
Decimal-equal to the source expected_answer. A naive last-number-in-text
check is deliberately NOT used: boxed answers sit mid-sentence followed by
units/other numbers (e.g. "\\boxed{90} carrots in 6 days"), which
false-rejects valid rows.
"""
from __future__ import annotations

import argparse
import collections
import json
import re
import urllib.request
from decimal import Decimal, InvalidOperation
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = "nvidia/OpenMathInstruct-2"
SPLIT = "train_1M"
EXPECTED_LICENSE = "cc-by-4.0"
N_GRAM = 10

NUM_RE = re.compile(r"^[+-]?(\d{1,3}(,\d{3})+|\d+)(\.\d+)?([eE][+-]?\d+)?$")
BOXED_RE = re.compile(r"\\boxed\{([^{}]*)\}")
BAD_TYPE_RE = re.compile(r"multiple choice|which of the following|\bprove\b|find all\b", re.I)
CALC_ANNOT_RE = re.compile(r"<<[^>]*>>")


def parse_num(text):
    """Single finite number or None. Accepts optional \\boxed{}, commas, $. Rejects fractions/tuples/pi/etc."""
    if text is None:
        return None
    t = str(text).strip()
    m = BOXED_RE.search(t)
    if m:
        t = m.group(1).strip()
    t = t.replace(",", "").strip().strip("$").strip()
    if not NUM_RE.match(t):
        return None
    try:
        return Decimal(t)
    except InvalidOperation:
        return None


def canonical(d: Decimal) -> str:
    if d == d.to_integral_value():
        return str(int(d))
    return format(d.normalize(), "f")


def words_of(text: str) -> list[str]:
    return re.findall(r"\w+", (text or "").lower())


def grams_of(text: str) -> set[tuple[str, ...]]:
    ws = words_of(text)
    return {tuple(ws[i:i + N_GRAM]) for i in range(len(ws) - N_GRAM + 1)}


def fetch_license() -> tuple[str, str]:
    with urllib.request.urlopen(f"https://huggingface.co/api/datasets/{REPO}", timeout=60) as r:
        card = json.load(r)
    lic = (card.get("cardData") or {}).get("license")
    if isinstance(lic, list):
        lic = lic[0] if lic else None
    return str(lic), str(card.get("sha"))


def benchmark_grams() -> dict[str, dict]:
    """Screening only: benchmark prompts are loaded to build gram sets, never written out."""
    from datasets import load_dataset

    sources = {
        "gsm8k_test": ("openai/gsm8k", "main", "test", "question"),
        "aime2026": ("MathArena/aime_2026", None, "train", "problem"),
        "hmmt_feb2026": ("MathArena/hmmt_feb_2026", None, "train", "problem"),
    }
    out = {}
    for name, (repo, config, split, field) in sources.items():
        ds = load_dataset(repo, config, split=split) if config else load_dataset(repo, split=split)
        prompts = [str(row[field]) for row in ds]
        grams: set[tuple[str, ...]] = set()
        for p in prompts:
            grams |= grams_of(p)
        out[name] = {"prompts": len(prompts), "grams": len(grams), "gram_set": grams}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=2500)
    ap.add_argument("--out", default=str(ROOT / "data" / "candidates_openmath_sample.jsonl"))
    args = ap.parse_args()

    license_str, sha = fetch_license()
    if license_str != EXPECTED_LICENSE:
        raise SystemExit(f"license mismatch: HF cardData license={license_str!r}, expected {EXPECTED_LICENSE!r}")

    from datasets import load_dataset

    reasons: collections.Counter = collections.Counter()
    by_source: collections.Counter = collections.Counter()
    answer_kinds: collections.Counter = collections.Counter()
    candidates = []  # dicts with _idx/_source kept aside until after screening
    calc_stripped = 0
    boxed_unwrapped = 0

    stream = load_dataset(REPO, split=SPLIT, streaming=True)
    streamed = 0
    for idx, row in enumerate(stream):
        if idx >= args.limit:
            break
        streamed += 1
        problem = (row.get("problem") or "").strip()
        solution = (row.get("generated_solution") or "").strip()
        expected_raw = row.get("expected_answer")

        if not (40 <= len(problem) <= 600):
            reasons["problem_len_not_40_600"] += 1; continue
        if not (12 <= len(words_of(problem)) <= 115):
            reasons["problem_words_not_12_115"] += 1; continue
        if not (80 <= len(solution) <= 1500):
            reasons["solution_len_not_80_1500"] += 1; continue
        if "\\" in problem or "^" in problem or "{" in problem or "}" in problem or "$$" in problem:
            reasons["symbolic_latex_in_problem"] += 1; continue
        if re.search(r"\$(?!\s*\d)", problem):
            # '$' not introducing a currency amount -> math-mode $...$, not a word problem
            reasons["math_dollar_in_problem"] += 1; continue
        if not re.search(r"\d", problem):
            reasons["no_digit_in_problem"] += 1; continue
        if "?" not in problem:
            reasons["no_question_in_problem"] += 1; continue
        if BAD_TYPE_RE.search(problem):
            reasons["bad_problem_type"] += 1; continue
        expected = parse_num(expected_raw)
        if expected is None:
            reasons["expected_not_single_numeric"] += 1; continue
        boxed = list(BOXED_RE.finditer(solution))
        if not boxed:
            reasons["no_boxed_final"] += 1; continue
        boxed_val = parse_num(boxed[-1].group(1))
        if boxed_val is None:
            reasons["boxed_not_single_numeric"] += 1; continue
        if boxed_val != expected:
            reasons["boxed_ne_expected"] += 1; continue
        if "?" in solution[boxed[-1].end():]:
            reasons["question_after_boxed"] += 1; continue

        # PASS filters. Normalize only formatting of the verified final value.
        body, n_calc = CALC_ANNOT_RE.subn("", solution)
        calc_stripped += n_calc
        canon = canonical(expected)
        last = list(BOXED_RE.finditer(body))[-1]
        body = body[:last.start()] + canon + body[last.end():]
        boxed_unwrapped += 1
        output = body.rstrip()
        if output.splitlines()[-1].strip() != f"#### {canon}":
            output = output + f"\n#### {canon}"

        candidates.append({
            "id": f"openmath2_train1M_{idx:06d}",
            "prompt": problem,
            "output": output,
            "license": license_str,
            "_idx": idx,
            "_source": row.get("problem_source"),
            "_expected": expected,
        })
        by_source[row.get("problem_source")] += 1
        answer_kinds["negative" if expected < 0 else ("integer" if expected == expected.to_integral_value() else "decimal")] += 1

    pass_pre_screen = len(candidates)

    # Exact-duplicate prompts (normalized), keep first.
    seen: set[str] = set()
    deduped = []
    dup_dropped = 0
    for c in candidates:
        key = " ".join(words_of(c["prompt"]))
        if key in seen:
            dup_dropped += 1
            continue
        seen.add(key)
        deduped.append(c)

    # 10-gram prompt decontamination screen (any shared 10-gram = hit, drop).
    bench = benchmark_grams()
    hits_per_source: collections.Counter = collections.Counter()
    hit_ids: list[str] = []
    kept = []
    for c in deduped:
        cgrams = grams_of(c["prompt"])
        hit_sources = [name for name, b in bench.items() if cgrams & b["gram_set"]]
        if hit_sources:
            hit_ids.append(c["id"])
            for s in hit_sources:
                hits_per_source[s] += 1
        else:
            kept.append(c)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="\n") as f:
        for c in kept:
            rec = {"id": c["id"], "prompt": c["prompt"], "output": c["output"], "license": c["license"]}
            f.write(json.dumps(rec, ensure_ascii=False, sort_keys=True) + "\n")

    out_lens = sorted(len(c["output"]) for c in kept)
    summary = {
        "repo": REPO, "split": SPLIT, "sha": sha, "license_cardData": license_str,
        "streamed": streamed, "pass_filters": pass_pre_screen,
        "reject_reasons": dict(sorted(reasons.items())),
        "pass_by_problem_source": dict(sorted((k, v) for k, v in by_source.items() if k)),
        "answer_kinds_pass_filters": dict(answer_kinds),
        "duplicate_prompts_dropped": dup_dropped,
        "benchmarks": {k: {"prompts": v["prompts"], "distinct_10grams": v["grams"]} for k, v in bench.items()},
        "decon_hits_per_benchmark": dict(hits_per_source),
        "decon_unique_rows_dropped": len(hit_ids),
        "decon_hit_ids": hit_ids,
        "calc_annotations_stripped": calc_stripped,
        "boxed_unwrapped": boxed_unwrapped,
        "final_written": len(kept),
        "output_chars_min_median_max": [out_lens[0], out_lens[len(out_lens) // 2], out_lens[-1]] if out_lens else None,
        "out_path": str(out_path),
    }
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
