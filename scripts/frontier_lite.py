#!/usr/bin/env python3
"""Frontier-lite benchmark runner for the v9 4B pivot (G3 stock-base gate).

Scores an untuned (or adapter-loaded) model on a fixed suite of public
held-out sets using greedy batched HF generation (no vLLM). Heavy model
imports live inside functions so the pure loaders/graders are CPU-testable
without a GPU or a model download.

Benchmarks (caps and batch sizes -- the run header records the caps used):

    mmlu_pro_180          cap 192   batch 8
    gpqa_diamond_full198  cap 192   batch 8   (gated; failures -> skipped_gated)
    gsm8k_canary_60       cap 384   batch 8
    aime2026_30           cap 1024  batch 4
    hmmt_feb2026_33       cap 1024  batch 4
    lcb_latest60          cap 768   batch 4
    humanevalplus_80      cap 256   batch 4
    ifbench_100           cap 640   batch 4
    bfcl_lite_100          cap 256   batch 8   (see BFCL note below)

NOTE on bfcl_lite_100: simple_python 40 + multiple 30 + irrelevance 30 = 100
items; the suite total is therefore 841 items (643 when GPQA skips gated).

Prompt rendering reuses the fixed benchmark_v8 prefix discipline:
ChatML user turn, then assistant + the closed empty-think block
("<think>\\n\\n</think>\\n\\n"); every rendered prompt is asserted to end
with that empty-think prefix.

Dataset schemas (verified 2026-12-10 via
https://datasets-server.huggingface.co/info and /rows -- note the
datasets-server host, the huggingface.co/api/datasets-server path 404s):

- TIGER-Lab/MMLU-Pro, config "default", split "test" (12032 rows):
  question_id (int64), question (str), options (list[str], 3-10),
  answer (str, letter "A".."J"), answer_index (int64),
  cot_content (str), category (str), src (str).
- Idavidrein/gpqa, config "gpqa_diamond", split "train" (198 rows, gated
  auto; sha 83022cef...): "Question", "Correct Answer",
  "Incorrect Answer 1", "Incorrect Answer 2", "Incorrect Answer 3",
  "High-level domain", "Subdomain". /info returns 401 without a token.
- openai/gsm8k, config "main", split "test" (1319 rows):
  question (str), answer (str, reasoning with <<...>> calculator
  annotations and a final "#### <number>" line).
- MathArena/aime_2026, config "default", split "train" (30 rows):
  problem_idx (int64), answer (int64), problem (str).
- MathArena/hmmt_feb_2026, config "default", split "train" (33 rows):
  problem_idx (int64), answer (str, LaTeX), problem (str),
  problem_type (list[str]).
- livecodebench/code_generation_lite: script dataset (datasets-server
  returns 501); rows come from test.jsonl..test6.jsonl via the loader
  script fields question_title, question_content, platform,
  question_id, contest_id, contest_date (ISO str), starter_code,
  difficulty, public_test_cases (JSON str: [{"input","output",
  "testtype"}]), private_test_cases (base64 zlib+pickle of a JSON-str
  of the same shape; decoded here WITHOUT unpickling -- see
  _decode_lcb_private_safe), metadata (JSON str, e.g.
  {"func_name": "countSeniors"}). The six jsonl files total ~4.5 GB
  (verified by HEAD: 1.25/0.71/0.62/1.20/0.56/0.13 GB), so the loader
  streams them newest-first (test6 -> test) at the pinned revision,
  keeps contest_date >= 2024-09-01 + starter_code rows, and stops at
  180 candidates -- the latest contests this benchmark is named for.
  Functional tests encode arguments as
  newline-separated JSON values (one JSON value per line) and the
  expected output as a JSON value; call-based grading is
  func(*[json.loads(line) for line in input.split("\\n")]), matching
  upstream LiveCodeBench grade_call_based.
- evalplus/humanevalplus, config "default", split "test" (164 rows):
  task_id (str), prompt (str, signature+docstring), canonical_solution
  (str), entry_point (str), test (str, defines check(candidate)).
- allenai/IFBench_test, config "default", split "train" (300 rows
  despite the name): key (str), prompt (str), instruction_id_list
  (list[str]), kwargs (list[dict] parallel to instruction_id_list,
  many null-valued keys that the upstream strict grader filters out).
  First-instruction prefixes in the 300: format 91, words 80, count 53,
  ratio 34, sentence 22, custom 11, repeat 9.
- Gorilla BFCL (local clone, files found by find_bfcl_file): question
  files BFCL_v4_{simple_python,multiple,irrelevance}.json under
  berkeley-function-call-leaderboard/bfcl_eval/data/ in current main
  (older layouts: BFCL_v3_* under .../data/), rows {"id",
  "question": [[{"role","content"}]], "function": [schemas]}.
  Answer files in the sibling possible_answer/ dir:
  {"id", "ground_truth": [{func_name: {param: [allowed, ...]}}]}.
  There is no possible_answer file for irrelevance: expected = [].
  The loader searches known v4/v3 layouts and falls back to a glob, so
  either clone vintage works. Grading here is a custom prompt-mode
  grader (exact name + arguments against the allowed-value lists),
  NOT the official BFCL Overall/AST score.

Grader semantics (all pure functions, unit-tested):
- MCQ: last "Answer: X", else last \\boxed{X}, else last (X), else
  last **X**, else last standalone-letter line.
- Competition: last \\boxed{} (brace-nesting aware), normalised exact
  match with a numeric fallback (\\frac{a}{b}, a/b, decimals -> Fraction).
- GSM8K: value after the last "####", comma-insensitive Decimal equality.
- Code: first ```python block (else first fenced block, else raw text),
  executed in a subprocess with a scrubbed environment (no HF/token
  env vars) under a per-benchmark timeout.
- BFCL: JSON list of calls or <tool_call> JSON; exact tool name and
  arguments vs ground truth (irrelevance: empty list is correct).
- IFBench: upstream strict prompt-level verifier via the cloned repo
  (evaluation_lib.test_instruction_following_strict, falling back to
  ifbench.instructions_registry); import failure -> skipped_import,
  never fabricated scores.

Output JSON has NO blended score anywhere: per-benchmark n / parsed /
truncated_or_unparseable / correct / rate / Wilson CI / per-category /
<=5 wrong samples, plus a manifest of sorted item ids (GPQA: sha256
hashes of question+gold only -- GPQA question text never enters the
output).

Examples (GPU work -- announce first):
    python scripts/frontier_lite.py --out frontier_lite_base.json
    python scripts/frontier_lite.py --benchmarks gsm8k_canary_60 \\
        --base <snapshot> --max-seq-len 8192 --out lite.json
"""

from __future__ import annotations

import argparse
import ast
import base64
import copy
import hashlib
import json
import os
import random
import re
import subprocess
import sys
import tempfile
import time
import zlib
from collections import defaultdict
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:  # allow running as a script
    sys.path.insert(0, str(ROOT))

try:  # reuse the pinned benchmark_v8 prompt discipline verbatim
    from scripts.benchmark_v8 import ASSISTANT, THINK_OPEN, wilson_ci
    from scripts import benchmark_v8 as _benchmark_v8
except Exception:  # pragma: no cover - import layout fallback
    try:
        from benchmark_v8 import ASSISTANT, THINK_OPEN, wilson_ci  # type: ignore
        import benchmark_v8 as _benchmark_v8  # type: ignore
    except Exception:  # pragma: no cover
        ASSISTANT = "<|im_start|>assistant\n"
        THINK_OPEN = "<think>\n\n</think>\n\n"
        _benchmark_v8 = None

        def wilson_ci(rate, n, z=1.96):  # identical copy, fallback only
            if n <= 0:
                return (0.0, 1.0)
            denom = 1.0 + z * z / n
            centre = (rate + z * z / (2 * n)) / denom
            margin = z * ((rate * (1 - rate) / n + z * z / (4 * n * n)) ** 0.5) / denom
            return (max(0.0, centre - margin), min(1.0, centre + margin))


# No silent default base (same pattern as benchmark_v8.BASE): --base or
# LORALLM_BASE must name the snapshot; loaders fail loud when unset.
BASE = Path(os.environ["LORALLM_BASE"]) if os.environ.get("LORALLM_BASE") else None

SEED = 20261209

ALL_BENCHMARKS = [
    "mmlu_pro_180",
    "gpqa_diamond_full198",
    "gsm8k_canary_60",
    "aime2026_30",
    "hmmt_feb2026_33",
    "lcb_latest60",
    "humanevalplus_80",
    "ifbench_100",
    "bfcl_lite_100",
]

CAPS = {
    "mmlu_pro_180": 192,
    "gpqa_diamond_full198": 192,
    "gsm8k_canary_60": 384,
    "aime2026_30": 1024,
    "hmmt_feb2026_33": 1024,
    "lcb_latest60": 768,
    "humanevalplus_80": 256,
    "ifbench_100": 640,
    "bfcl_lite_100": 256,
}

DEFAULT_BATCH_SIZE = 8
BATCH_SIZES = {  # code / long-generation benchmarks run at batch 4
    "aime2026_30": 4,
    "hmmt_feb2026_33": 4,
    "lcb_latest60": 4,
    "humanevalplus_80": 4,
    "ifbench_100": 4,
}

BFCL_COUNTS = {"simple_python": 40, "multiple": 30, "irrelevance": 30}

MCQ_LETTERS = "ABCDEFGHIJ"
MCQ_INSTRUCTION = (
    "Reason briefly, then give your final answer on its own line in the "
    "form 'Answer: X' where X is the option letter."
)


class BenchmarkSkipped(Exception):
    """A benchmark that cannot run, recorded with a stable reason code."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


# --------------------------------------------------------------------------
# Prompt rendering (pinned empty-think ChatML prefix)
# --------------------------------------------------------------------------

def render_prompt(user_text: str, thinking: bool = False) -> str:
    """Render one user turn.

    Default (deployment regime): pinned closed empty-think prefix.
    thinking=True: assistant turn opens ``<think>`` and stays open, so the
    model generates a reasoning trace before its answer (thinking regime;
    paired stock-vs-trained comparisons only, never mixed with the
    non-thinking stock floor).
    """
    if thinking:
        prompt = f"<|im_start|>user\n{user_text}<|im_end|>\n" + ASSISTANT + "<think>\n"
        assert prompt.endswith(ASSISTANT + "<think>\n")
        return prompt
    prompt = (
        f"<|im_start|>user\n{user_text}<|im_end|>\n" + ASSISTANT + THINK_OPEN
    )
    assert prompt.endswith(ASSISTANT + THINK_OPEN), "rendered prompt lost think prefix"
    assert prompt.endswith(THINK_OPEN)
    return prompt


def _mcq_prompt(question: str, options: list[str]) -> str:
    lines = "\n".join(f"{MCQ_LETTERS[i]}. {opt}" for i, opt in enumerate(options))
    return f"{question}\n\n{lines}\n\n{MCQ_INSTRUCTION}"


# --------------------------------------------------------------------------
# Environment scrubbing for code execution
# --------------------------------------------------------------------------

_SENSITIVE_MARKERS = ("TOKEN", "SECRET", "API_KEY", "APIKEY", "PASSWORD", "HF_")


def scrubbed_env() -> dict:
    """os.environ minus anything token/secret-like (incl. HF_TOKEN)."""
    env = {}
    for key, value in os.environ.items():
        upper = key.upper()
        if any(marker in upper for marker in _SENSITIVE_MARKERS):
            continue
        env[key] = value
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


# --------------------------------------------------------------------------
# Selection helpers (pure, seeded)
# --------------------------------------------------------------------------

def seeded_sample(items: list, n: int, seed: int = SEED) -> list:
    """Deterministic seeded sample (same seed -> same items)."""
    pool = list(items)
    if n >= len(pool):
        return pool
    rng = random.Random(seed)
    rng.shuffle(pool)
    return pool[:n]


def _largest_remainder_alloc(counts: dict, total: int) -> dict:
    """Proportional allocation with largest-remainder rounding."""
    n_total = sum(counts.values())
    if n_total <= 0 or total <= 0:
        return {key: 0 for key in counts}
    if total >= n_total:
        return dict(counts)
    raw = {key: total * count / n_total for key, count in counts.items()}
    alloc = {key: int(value) for key, value in raw.items()}
    remaining = total - sum(alloc.values())
    by_remainder = sorted(counts, key=lambda k: (-(raw[k] - alloc[k]), str(k)))
    for key in by_remainder[:remaining]:
        alloc[key] += 1
    return alloc


def stratified_proportional(items: list, key_fn, total: int, seed: int = SEED) -> list:
    """Seeded proportional sample stratified by key_fn(item)."""
    groups: dict = defaultdict(list)
    for item in items:
        groups[key_fn(item)].append(item)
    rng = random.Random(seed)
    for key in sorted(groups, key=str):
        rng.shuffle(groups[key])
    alloc = _largest_remainder_alloc({k: len(v) for k, v in groups.items()}, total)
    chosen = []
    for key in sorted(groups, key=str):
        chosen.extend(groups[key][: alloc.get(key, 0)])
    return chosen


def select_with_min_per_category(
    items: list, key_fn, total: int, min_per: int, seed: int = SEED
) -> list:
    """Seeded selection guaranteeing ~min_per items per category.

    Allocates min_per to every category that has that many (capped by
    availability), then fills the rest round-robin over categories in
    sorted order from their shuffled pools. Deterministic per seed.
    """
    groups: dict = defaultdict(list)
    for item in items:
        groups[key_fn(item)].append(item)
    rng = random.Random(seed)
    for key in sorted(groups, key=str):
        rng.shuffle(groups[key])
    chosen: list = []
    taken = {key: 0 for key in groups}
    for key in sorted(groups, key=str):
        take = min(min_per, len(groups[key]), total - len(chosen))
        if take > 0:
            chosen.extend(groups[key][:take])
            taken[key] = take
    while len(chosen) < total:
        progressed = False
        for key in sorted(groups, key=str):
            if len(chosen) >= total:
                break
            if taken[key] < len(groups[key]):
                chosen.append(groups[key][taken[key]])
                taken[key] += 1
                progressed = True
        if not progressed:
            break
    return chosen


# --------------------------------------------------------------------------
# MCQ / competition / GSM graders (pure)
# --------------------------------------------------------------------------

def extract_boxed_all(text: str) -> list[str]:
    """All \\boxed{...} contents (brace-nesting and escape aware)."""
    results = []
    needle = "\\boxed"
    pos = 0
    while True:
        idx = text.find(needle, pos)
        if idx < 0:
            return results
        i = idx + len(needle)
        while i < len(text) and text[i] in " \t\r\n":
            i += 1
        if i >= len(text) or text[i] != "{":
            pos = idx + len(needle)
            continue
        depth = 0
        j = i
        while j < len(text):
            char = text[j]
            if char == "\\" and j + 1 < len(text):
                j += 2
                continue
            if char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    break
            j += 1
        if depth != 0:
            return results
        results.append(text[i + 1 : j])
        pos = j + 1


def extract_boxed(text: str) -> str | None:
    """Last \\boxed{...} content, or None."""
    found = extract_boxed_all(text or "")
    return found[-1] if found else None


def extract_mcq_letter(text: str, letters: str = MCQ_LETTERS) -> str | None:
    """Extract an MCQ letter: last 'Answer: X' > boxed > (X) > **X** > line."""
    if not text:
        return None
    valid = set(letters)

    def last_of(pattern: str) -> str | None:
        hits = [m.group(1).upper() for m in re.finditer(pattern, text)]
        hits = [h for h in hits if h in valid]
        return hits[-1] if hits else None

    hit = last_of(
        r"(?i)\banswer\s*(?:[:=]|is)\s*\*{0,2}\(?\[?([A-J])(?![A-Za-z0-9])"
    )
    if hit:
        return hit
    boxed_hits = [
        content.strip().upper()
        for content in extract_boxed_all(text)
        if len(content.strip()) == 1 and content.strip().upper() in valid
    ]
    if boxed_hits:
        return boxed_hits[-1]
    hit = last_of(r"\(([A-J])\)")
    if hit:
        return hit
    hit = last_of(r"\*\*([A-J])\*\*")
    if hit:
        return hit
    for line in reversed(text.splitlines()):
        cleaned = line.strip().strip("*").rstrip(".").rstrip(":").strip()
        if len(cleaned) == 1 and cleaned.upper() in valid:
            return cleaned.upper()
    return None


def _parse_number_fraction(value: str) -> Fraction | None:
    """Parse int/decimal/a/b/\\frac{a}{b} (simple nesting) to a Fraction."""
    if value is None:
        return None
    text = str(value).strip()
    text = text.replace("$", "").replace("\\left", "").replace("\\right", "")
    text = re.sub(r"\s+", "", text)
    match = re.fullmatch(r"\\d?frac\{([^{}]+)\}\{([^{}]+)\}", text)
    if match:
        num = _parse_number_fraction(match.group(1))
        den = _parse_number_fraction(match.group(2))
        if num is None or den is None or den == 0:
            return None
        return num / den
    if "/" in text:
        parts = text.split("/")
        if len(parts) != 2:
            return None
        num = _parse_number_fraction(parts[0])
        den = _parse_number_fraction(parts[1])
        if num is None or den is None or den == 0:
            return None
        return num / den
    text = re.sub(r"(?<=\d),(?=\d)", "", text)
    try:
        return Fraction(Decimal(text))
    except (InvalidOperation, ValueError, ArithmeticError):
        return None


def _normalize_competition(value) -> str:
    text = str(value).strip()
    boxed = extract_boxed(text)
    if boxed is not None:
        text = boxed.strip()
    text = text.replace("$", "").replace("\\left", "").replace("\\right", "")
    text = re.sub(r"\\text\{([^{}]*)\}", r"\1", text)
    text = re.sub(r"\s+", "", text).rstrip(".")
    fraction = _parse_number_fraction(text)
    if fraction is not None:
        return f"num:{fraction.numerator}/{fraction.denominator}"
    return text.lower()


def grade_competition(output: str, expected) -> bool:
    """Boxed-normalised exact match with numeric (Fraction) fallback."""
    if output is None:
        return False
    got = extract_boxed(str(output))
    if got is None:
        got = str(output)
    return _normalize_competition(got) == _normalize_competition(expected)


def _parse_decimal(text) -> Decimal | None:
    if text is None:
        return None
    cleaned = str(text).strip().replace("$", "").replace("%", "")
    cleaned = re.sub(r"(?<=\d),(?=\d)", "", cleaned)
    try:
        return Decimal(cleaned)
    except (InvalidOperation, ValueError):
        return None


def extract_gsm_number(text: str) -> Decimal | None:
    """Number after the last '####' (comma-insensitive), or None."""
    if not text or "####" not in text:
        return None
    tail = text.rsplit("####", 1)[1]
    match = re.search(r"-?\d[\d,]*(?:\.\d+)?", tail)
    if not match:
        return None
    return _parse_decimal(match.group(0))


def gsm_gold_value(answer_text: str):
    """Gold final value from a GSM8K 'answer' field (after ####)."""
    if answer_text and "####" in str(answer_text):
        return str(answer_text).rsplit("####", 1)[1].strip()
    return answer_text


def grade_gsm(output: str, expected) -> bool:
    got = extract_gsm_number(output or "")
    want = _parse_decimal(gsm_gold_value(str(expected)))
    return got is not None and want is not None and got == want


# --------------------------------------------------------------------------
# Code extraction / execution graders
# --------------------------------------------------------------------------

def extract_code_block(text: str) -> str:
    """First ```python block, else first fenced block, else the raw text."""
    if not text:
        return ""
    match = re.search(r"```python\b[^\n]*\n(.*?)```", text, re.DOTALL | re.IGNORECASE)
    if match:
        return match.group(1).strip()
    match = re.search(r"```[A-Za-z0-9_-]*[^\n]*\n(.*?)```", text, re.DOTALL | re.IGNORECASE)
    if match:
        return match.group(1).strip()
    match = re.search(r"```python\b[^\n]*\n(.*)$", text, re.DOTALL | re.IGNORECASE)
    if match:  # unclosed fence: take the rest
        return match.group(1).strip()
    # Raw fallback: strip only surrounding newlines so an indented
    # function-body completion keeps its indentation (HumanEval+).
    return text.strip("\n")


def run_code_items(script: str, timeout: float = 5.0, marker: str | None = None) -> bool:
    """Run a script in a subprocess (scrubbed env); True iff it passes."""
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "candidate.py"
        path.write_text(script, encoding="utf-8")
        try:
            proc = subprocess.run(
                [sys.executable, str(path)],
                capture_output=True,
                text=True,
                timeout=timeout,
                env=scrubbed_env(),
                cwd=tmp,
            )
        except (subprocess.TimeoutExpired, OSError):
            return False
    if proc.returncode != 0:
        return False
    return marker is None or marker in (proc.stdout or "")


def _entry_point_from_prompt(source_prompt: str) -> str | None:
    match = re.search(r"def\s+([A-Za-z_]\w*)\s*\(", source_prompt or "")
    return match.group(1) if match else None


def build_humaneval_script(
    source_prompt: str, completion: str, test_code: str, entry_point: str
) -> str:
    """prompt + completion + test + check(entry_point), per HumanEval+."""
    return (
        source_prompt.rstrip("\n")
        + "\n"
        + completion.rstrip("\n")
        + "\n\n"
        + test_code.rstrip("\n")
        + f"\ncheck({entry_point})\n"
    )


def grade_humaneval_output(output: str, meta: dict, timeout: float = 2.0) -> bool:
    completion = extract_code_block(output or "")
    if not completion.strip():
        return False
    entry = meta.get("entry_point") or _entry_point_from_prompt(meta.get("source_prompt", ""))
    if not entry or not re.fullmatch(r"[A-Za-z_]\w*", entry):
        return False
    script = build_humaneval_script(
        meta.get("source_prompt", ""), completion, meta.get("test", ""), entry
    )
    return run_code_items(script, timeout=timeout)


def _clean_if_main(code: str) -> str:
    """Unwrap a trailing `if __name__ == '__main__':` block (LCB-style)."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return code
    if not tree.body:
        return code
    last = tree.body[-1]
    if isinstance(last, ast.If):
        try:
            condition = ast.unparse(last.test).strip()
        except Exception:  # noqa: BLE001
            condition = ""
        if condition.replace("'", '"') == '__name__ == "__main__"':
            body = list(tree.body[:-1]) + list(last.body)
            module = ast.Module(body=body, type_ignores=[])
            ast.fix_missing_locations(module)
            return ast.unparse(module)
    return code


_LCB_HEADER = (
    "from typing import *\nfrom collections import *\nfrom heapq import *\n"
    "from bisect import *\nfrom copy import *\nfrom math import *\n"
    "from itertools import *\nfrom functools import *\nfrom operator import *\n"
    "import string, re, datetime, collections, heapq, bisect, copy, math\n"
    "import random, statistics, itertools, functools, operator, json, sys\n"
    "sys.setrecursionlimit(50000)\n"
)

_LCB_DRIVER = '''
_fl_func_name = __FL_FUNC_NAME__
_fl_tests = __FL_TESTS__

def _fl_resolve():
    if _fl_func_name in globals():
        return globals()[_fl_func_name]
    sol = globals().get("Solution")
    if sol is not None:
        try:
            return getattr(sol(), _fl_func_name)
        except Exception:
            return getattr(sol, _fl_func_name, None)
    return None

def _fl_equal(a, b):
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    if isinstance(a, float) or isinstance(b, float):
        try:
            return abs(float(a) - float(b)) <= 1e-6 * max(1.0, abs(float(b)))
        except Exception:
            return False
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_fl_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_fl_equal(a[k], b[k]) for k in a)
    return a == b

_fl_fn = _fl_resolve()
_fl_ok = _fl_fn is not None
if _fl_ok:
    for _fl_t in _fl_tests:
        try:
            _fl_lines = [ln for ln in str(_fl_t.get("input", "")).split("\\n") if ln.strip() != ""]
            _fl_args = [json.loads(ln) for ln in _fl_lines]
            _fl_raw = _fl_t.get("output")
            try:
                _fl_exp = json.loads(_fl_raw) if isinstance(_fl_raw, str) else _fl_raw
            except Exception:
                _fl_exp = _fl_raw
            _fl_pred = _fl_fn(*_fl_args)
            if isinstance(_fl_pred, tuple):
                _fl_pred = list(_fl_pred)
            if not _fl_equal(_fl_pred, _fl_exp):
                _fl_ok = False
                break
        except Exception:
            _fl_ok = False
            break
print("FRONTIER_LITE_PASS" if _fl_ok else "FRONTIER_LITE_FAIL")
sys.exit(0 if _fl_ok else 1)
'''


def build_lcb_script(code: str, func_name: str, tests: list[dict]) -> str:
    """LCB call-based harness: resolve func/Solution.func, run JSON tests."""
    driver = _LCB_DRIVER.replace("__FL_FUNC_NAME__", repr(func_name))
    driver = driver.replace("__FL_TESTS__", repr(tests))
    return _LCB_HEADER + "\n" + _clean_if_main(code) + "\n" + driver


def grade_lcb_output(output: str, meta: dict, timeout: float = 5.0) -> bool:
    code = extract_code_block(output or "")
    if not code.strip() or not meta.get("func_name") or not meta.get("tests"):
        return False
    script = build_lcb_script(code, meta["func_name"], meta["tests"])
    return run_code_items(script, timeout=timeout, marker="FRONTIER_LITE_PASS")


def _decode_lcb_private_safe(encoded) -> list | None:
    """Decode LCB private_test_cases WITHOUT unpickling untrusted data.

    The blob is base64(zlib(pickle(JSON-str))). pickletools.genops only
    *parses* opcodes (no execution); we lift the first unicode string
    operand and json.loads it. Falls back to plain JSON strings/lists.
    """
    if encoded is None:
        return None
    if isinstance(encoded, (list, dict)):
        return encoded if isinstance(encoded, list) else None
    if not isinstance(encoded, str) or not encoded.strip():
        return None
    text = encoded.strip()
    try:
        value = json.loads(text)
        return value if isinstance(value, list) else None
    except ValueError:
        pass
    try:
        raw = zlib.decompress(base64.b64decode(text))
    except Exception:  # noqa: BLE001
        return None
    try:
        import pickletools

        for opcode, arg, _pos in pickletools.genops(raw):
            if opcode.name in {"SHORT_BINUNICODE", "BINUNICODE", "UNICODE"} and isinstance(arg, str):
                try:
                    value = json.loads(arg)
                except ValueError:
                    continue
                if isinstance(value, list):
                    return value
    except Exception:  # noqa: BLE001
        return None
    try:
        value = json.loads(raw.decode("utf-8"))
        return value if isinstance(value, list) else None
    except Exception:  # noqa: BLE001
        return None


def _loads_maybe_json(value):
    if isinstance(value, str):
        try:
            return json.loads(value)
        except ValueError:
            return value
    return value


def parse_lcb_tests(row: dict):
    """(func_name, tests, reason) from an LCB-lite row; reason None on success.

    Reads metadata (JSON str with "func_name"; also tolerates a
    "func_metadata" field/kkey from other LCB variants),
    public_test_cases (JSON str) and private_test_cases (safe decode,
    capped at 2 extra tests). Only functional tests are used.
    """
    metadata = _loads_maybe_json(row.get("metadata") or row.get("func_metadata") or {})
    func_name = None
    if isinstance(metadata, dict):
        func_name = metadata.get("func_name") or metadata.get("function_name")
        nested = metadata.get("func_metadata")
        if not func_name and isinstance(nested, dict):
            func_name = nested.get("func_name") or nested.get("function_name")
    func_name = func_name or row.get("func_name")

    public = _loads_maybe_json(
        row.get("public_test_cases") or row.get("test_cases") or row.get("public_tests") or []
    )
    if not isinstance(public, list):
        public = []
    tests = [
        {"input": t.get("input", ""), "output": t.get("output", "")}
        for t in public
        if isinstance(t, dict) and t.get("testtype") in (None, "functional")
    ]
    private = _decode_lcb_private_safe(row.get("private_test_cases"))
    if private:
        seen = {(t["input"], str(t["output"])) for t in tests}
        extra = [
            {"input": t.get("input", ""), "output": t.get("output", "")}
            for t in private
            if isinstance(t, dict)
            and t.get("testtype") in (None, "functional")
            and (t.get("input", ""), str(t.get("output", ""))) not in seen
        ]
        tests.extend(extra[:2])
    if not func_name:
        return None, [], "no func_name in metadata"
    if not tests:
        return None, [], "no functional tests in public_test_cases"
    return func_name, tests, None


# --------------------------------------------------------------------------
# BFCL call parsing / grading (custom prompt-mode grader)
# --------------------------------------------------------------------------

def _bfcl_normalize_call(obj):
    """One BFCL call object -> (name, args) or None. Supports several forms."""
    if not isinstance(obj, dict):
        return None
    name = None
    args = None
    for name_key in ("name", "tool", "function"):
        if isinstance(obj.get(name_key), str):
            name = obj[name_key]
            break
    for args_key in ("arguments", "parameters", "args", "params"):
        if args_key in obj:
            args = obj[args_key]
            break
    if name is not None:
        if args is None:
            args = {}
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except ValueError:
                return None
        if not isinstance(args, dict):
            return None
        return (name, args)
    if len(obj) == 1:
        (only_name, only_args), = obj.items()
        if isinstance(only_args, dict):
            return (only_name, only_args)
        if only_args is None:
            return (only_name, {})
    return None


def _bfcl_flatten_calls(value) -> list | None:
    if isinstance(value, list):
        calls = []
        for entry in value:
            call = _bfcl_normalize_call(entry)
            if call is None:
                return None
            calls.append(call)
        return calls
    if isinstance(value, dict):
        call = _bfcl_normalize_call(value)
        return [call] if call else None
    return None


def _bfcl_balanced_slice(text: str, opener: str) -> str | None:
    start = text.find(opener)
    if start < 0:
        return None
    closer = "]" if opener == "[" else "}"
    depth = 0
    in_string = False
    escaped = False
    for i in range(start, len(text)):
        char = text[i]
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == opener:
            depth += 1
        elif char == closer:
            depth -= 1
            if depth == 0:
                return text[start : i + 1]
    return None


def parse_bfcl_calls(text):
    """Parse BFCL prompt-mode output to [(name, args)], or None if unparseable.

    Accepts a JSON list of calls, a single call object, and <tool_call>
    JSON blocks (each a call object or a list of them).
    """
    if text is None:
        return None
    if isinstance(text, (list, dict)):
        return _bfcl_flatten_calls(text)
    stripped = str(text).strip()
    if not stripped:
        return None
    blocks = re.findall(r"<tool_call>(.*?)</tool_call>", stripped, re.DOTALL | re.IGNORECASE)
    if blocks:
        calls: list = []
        for block in blocks:
            try:
                value = json.loads(block.strip())
            except ValueError:
                return None
            flat = _bfcl_flatten_calls(value)
            if flat is None:
                return None
            calls.extend(flat)
        return calls
    candidates = [stripped]
    for opener in ("[", "{"):
        sliced = _bfcl_balanced_slice(stripped, opener)
        if sliced and sliced not in candidates:
            candidates.append(sliced)
    for candidate in candidates:
        try:
            value = json.loads(candidate)
        except ValueError:
            continue
        flat = _bfcl_flatten_calls(value)
        if flat is not None:
            return flat
    return None


def _bfcl_values_equal(got, allowed) -> bool:
    if isinstance(got, bool) or isinstance(allowed, bool):
        return isinstance(got, bool) and isinstance(allowed, bool) and got == allowed
    if got == allowed:
        return True
    if isinstance(got, (int, float)) and isinstance(allowed, (int, float)):
        return abs(float(got) - float(allowed)) <= 1e-9 * max(1.0, abs(float(allowed)))
    return False


def _bfcl_normalize_gt(ground_truth) -> list:
    """GT entries -> [(name, {param: [allowed...]})] (internal meta form)."""
    normalized = []
    for entry in ground_truth or []:
        if isinstance(entry, dict) and "name" in entry:
            normalized.append((entry["name"], dict(entry.get("arguments") or {})))
        elif isinstance(entry, (list, tuple)) and len(entry) == 2:
            normalized.append((entry[0], dict(entry[1])))
        elif isinstance(entry, dict) and len(entry) == 1:
            (name, args), = entry.items()
            normalized.append((name, dict(args or {})))
    return normalized


def grade_bfcl(output_or_calls, ground_truth) -> bool:
    """Custom BFCL-lite grader: exact name + arguments vs ground truth.

    Ground-truth arguments are allowed-value lists (BFCL format): a
    predicted value must equal one allowed value; a predicted omission
    is accepted only when "" is an allowed value; extra predicted
    arguments fail. Irrelevance ground truth is [] -- only an empty
    predicted list passes. This is NOT the official BFCL Overall score.
    """
    calls = (
        output_or_calls
        if isinstance(output_or_calls, list)
        else parse_bfcl_calls(output_or_calls)
    )
    if calls is None:
        return False
    # parsed entries may be tuples from parse_bfcl_calls or dicts from callers
    normalized_calls = []
    for call in calls:
        if isinstance(call, (list, tuple)) and len(call) == 2:
            normalized_calls.append((call[0], dict(call[1] or {})))
        else:
            single = _bfcl_normalize_call(call)
            if single is None:
                return False
            normalized_calls.append(single)
    expected = _bfcl_normalize_gt(ground_truth)
    if len(normalized_calls) != len(expected):
        return False
    for (got_name, got_args), (want_name, want_args) in zip(normalized_calls, expected):
        if got_name != want_name:
            return False
        if set(got_args) - set(want_args):
            return False
        for param, allowed in want_args.items():
            allowed_list = allowed if isinstance(allowed, list) else [allowed]
            if param not in got_args:
                if "" not in allowed_list:
                    return False
                continue
            if not any(_bfcl_values_equal(got_args[param], a) for a in allowed_list):
                return False
    return True


# --------------------------------------------------------------------------
# IFBench grader loading (cloned allenai/IFBench repo)
# --------------------------------------------------------------------------

def _grade_ifbench_registry(registry: dict, item: dict, output: str) -> bool:
    """Strict prompt-level check mirroring evaluation_lib's strict mode."""
    if not output or not output.strip():
        return False
    meta = item.get("meta") or {}
    instruction_ids = meta.get("instruction_id_list") or []
    kwargs_list = meta.get("kwargs") or []
    for index, instruction_id in enumerate(instruction_ids):
        instruction_cls = registry.get(instruction_id)
        if instruction_cls is None:
            return False
        instruction = instruction_cls(instruction_id)
        raw_kwargs = kwargs_list[index] if index < len(kwargs_list) else {}
        clean_kwargs = {
            k: v for k, v in copy.deepcopy(raw_kwargs or {}).items() if v is not None
        }
        instruction.build_description(**clean_kwargs)
        args = instruction.get_instruction_args()
        if args and "prompt" in args:
            instruction.build_description(prompt=item.get("prompt", ""))
        if not instruction.check_following(output):
            return False
    return bool(instruction_ids)


def load_ifbench_grader(repo_path):
    """Resolve the IFBench strict grader from a cloned repo.

    Attempts, in order (errors collected for skipped_import reporting):
      1. `import evaluation_lib` with repo root on sys.path (upstream
         run_eval.py layout) -> test_instruction_following_strict.
      2. `from ifbench import instructions_registry` -> INSTRUCTION_DICT.
      3. `from ifbench.instructions_registry import INSTRUCTION_DICT`.
      4. flat `import instructions_registry`.
    Returns (grade_fn(item, output) -> bool, errors, mode) with
    grade_fn None when every attempt fails.
    """
    errors: list[str] = []
    added = []
    root = Path(repo_path) if repo_path else None
    if root is not None and root.is_dir() and str(root) not in sys.path:
        sys.path.insert(0, str(root))
        added.append(str(root))
    try:
        try:
            import evaluation_lib

            strict_fn = getattr(evaluation_lib, "test_instruction_following_strict", None)
            input_example = getattr(evaluation_lib, "InputExample", None)
            if strict_fn is None or input_example is None:
                raise ImportError("evaluation_lib lacks strict/InputExample API")
            module_ref = evaluation_lib

            def grade_with_lib(item, output, _fn=strict_fn, _IE=input_example, _mod=module_ref):
                meta = item.get("meta") or {}
                inp = _IE(
                    key=str((item.get("meta") or {}).get("key", item.get("id", ""))),
                    instruction_id_list=list(meta.get("instruction_id_list") or []),
                    prompt=item.get("prompt", ""),
                    kwargs=copy.deepcopy(meta.get("kwargs") or []),
                )
                result = _fn(inp, {item.get("prompt", ""): output})
                return bool(getattr(result, "follow_all_instructions", False))

            return grade_with_lib, errors, "evaluation_lib"
        except Exception as exc:  # noqa: BLE001
            errors.append(f"evaluation_lib: {type(exc).__name__}: {exc}")

        registry = None
        registry_desc = None
        try:
            from ifbench import instructions_registry

            registry = instructions_registry.INSTRUCTION_DICT
            registry_desc = "ifbench.instructions_registry"
        except Exception as exc:  # noqa: BLE001
            errors.append(f"ifbench.instructions_registry: {type(exc).__name__}: {exc}")
        if registry is None:
            try:
                from ifbench.instructions_registry import INSTRUCTION_DICT

                registry = INSTRUCTION_DICT
                registry_desc = "ifbench.instructions_registry.INSTRUCTION_DICT"
            except Exception as exc:  # noqa: BLE001
                errors.append(
                    f"ifbench.instructions_registry.INSTRUCTION_DICT: "
                    f"{type(exc).__name__}: {exc}"
                )
        if registry is None:
            try:
                import instructions_registry as flat_registry

                registry = flat_registry.INSTRUCTION_DICT
                registry_desc = "instructions_registry (flat)"
            except Exception as exc:  # noqa: BLE001
                errors.append(f"instructions_registry (flat): {type(exc).__name__}: {exc}")
        if registry is not None:
            def grade_with_registry(item, output, _reg=dict(registry)):
                try:
                    return _grade_ifbench_registry(_reg, item, output)
                except Exception:  # noqa: BLE001 - verifier error = not followed
                    return False

            return grade_with_registry, errors, registry_desc
        return None, errors, None
    finally:
        for path in added:
            if path in sys.path:
                sys.path.remove(path)


# --------------------------------------------------------------------------
# HF loading plumbing
# --------------------------------------------------------------------------

def _hf_revision(repo: str) -> str:
    try:
        from huggingface_hub import HfApi

        info = HfApi().dataset_info(repo)
        return getattr(info, "sha", None) or "unknown"
    except Exception:  # noqa: BLE001
        return "unknown"


def _git_revision(path) -> str:
    try:
        proc = subprocess.run(
            ["git", "-C", str(path), "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=15,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return proc.stdout.strip()
    except Exception:  # noqa: BLE001
        pass
    return "unknown"


def _register_revision(ctx: dict, key: str, revision: str) -> None:
    revisions = ctx.setdefault("revisions", {})
    if key not in revisions:
        revisions[key] = revision or "unknown"


def _load_hf_rows(ctx: dict, repo: str, config: str | None, split: str) -> list[dict]:
    _register_revision(ctx, repo, _hf_revision(repo))
    from datasets import load_dataset

    if config:
        dataset = load_dataset(repo, config, split=split)
    else:
        dataset = load_dataset(repo, split=split)
    return [dict(row) for row in dataset]


def _new_ctx(**overrides) -> dict:
    ctx = {
        "seed": SEED,
        "ifbench_repo": None,
        "gorilla_repo": None,
        "revisions": {},
        "loader_skips": {},
        "ifbench_grader": None,
    }
    ctx.update(overrides)
    return ctx


# --------------------------------------------------------------------------
# Row -> item builders (pure; loaders below only fetch rows)
# --------------------------------------------------------------------------

def _item(item_id, benchmark, prompt, expected, meta, cap) -> dict:
    return {
        "id": str(item_id),
        "benchmark": benchmark,
        "prompt": prompt,
        "expected": expected,
        "meta": meta,
        "cap": cap,
    }


def items_from_mmlu_rows(rows: list[dict], total: int = 180, seed: int = SEED) -> list[dict]:
    # From-nowhere ids first so selection is stable regardless of row order.
    def key_fn(row):
        return row.get("category") or "unknown"

    chosen = stratified_proportional(rows, key_fn, total, seed=seed)
    items = []
    for row in chosen:
        options = [str(o) for o in (row.get("options") or [])]
        answer = str(row.get("answer", "")).strip().upper()
        if len(answer) != 1 or answer not in MCQ_LETTERS:
            answer_index = row.get("answer_index")
            if isinstance(answer_index, int) and 0 <= answer_index < len(options):
                answer = MCQ_LETTERS[answer_index]
        item_id = row.get("question_id", row.get("id", "unknown"))
        items.append(
            _item(
                f"mmlu_pro_{item_id}",
                "mmlu_pro_180",
                _mcq_prompt(str(row.get("question", "")), options),
                answer,
                {"category": row.get("category") or "unknown"},
                CAPS["mmlu_pro_180"],
            )
        )
    items.sort(key=lambda it: it["id"])
    return items


def items_from_gpqa_rows(rows: list[dict], seed: int = SEED) -> list[dict]:
    # Fields (verified): "Question", "Correct Answer",
    # "Incorrect Answer 1..3", "High-level domain", "Subdomain".
    rng = random.Random(seed)
    items = []
    for row in rows:
        question = str(row.get("Question", "")).strip()
        correct = str(row.get("Correct Answer", "")).strip()
        incorrect = [
            str(row.get(f"Incorrect Answer {i}", "")).strip() for i in (1, 2, 3)
        ]
        raw = [correct] + incorrect
        if not question or len(raw) != 4 or any(not opt for opt in raw):
            continue
        order = list(range(4))
        rng.shuffle(order)
        options = [raw[i] for i in order]
        gold = MCQ_LETTERS[order.index(0)]
        # Manifest identity is the hash only; never store question text.
        item_id = hashlib.sha256((question + gold).encode("utf-8")).hexdigest()
        items.append(
            _item(
                item_id,
                "gpqa_diamond_full198",
                _mcq_prompt(question, options),
                gold,
                {
                    "category": row.get("Subdomain") or row.get("High-level domain") or "unknown",
                    "domain": row.get("High-level domain") or "unknown",
                },
                CAPS["gpqa_diamond_full198"],
            )
        )
    return items


def items_from_gsm_rows(rows: list[dict], total: int = 60, seed: int = SEED) -> list[dict]:
    indexed = [dict(row, _idx=i) for i, row in enumerate(rows)]
    chosen = seeded_sample(indexed, total, seed=seed)
    chosen.sort(key=lambda r: r["_idx"])
    items = []
    for row in chosen:
        gold = gsm_gold_value(str(row.get("answer", "")))
        prompt = (
            str(row.get("question", "")).strip()
            + "\n\nReason step by step briefly, then give the final numerical "
            "answer on its own line in the form '#### <number>'."
        )
        items.append(
            _item(
                f"gsm8k_test_{row['_idx']}",
                "gsm8k_canary_60",
                prompt,
                str(gold).strip(),
                {"category": "gsm8k_test"},
                CAPS["gsm8k_canary_60"],
            )
        )
    return items


def items_from_competition_rows(rows: list[dict], benchmark: str) -> list[dict]:
    def sort_key(row):
        try:
            return int(row.get("problem_idx"))
        except (TypeError, ValueError):
            return str(row.get("problem_idx", ""))

    items = []
    for row in sorted(rows, key=sort_key):
        idx = row.get("problem_idx")
        problem_type = row.get("problem_type") or []
        if isinstance(problem_type, list) and problem_type:
            category = str(problem_type[0])
        else:
            category = benchmark
        prompt = (
            str(row.get("problem", "")).strip()
            + "\n\nReason step by step, then put your final answer inside "
            "\\boxed{}."
        )
        items.append(
            _item(
                f"{benchmark}_{idx}",
                benchmark,
                prompt,
                str(row.get("answer", "")).strip(),
                {"category": category},
                CAPS[benchmark],
            )
        )
    return items


def items_from_lcb_rows(rows: list[dict], total: int = 60, seed: int = SEED):
    """(items, loader_skips) for LCB function-style problems >= 2024-09-01.

    Latest-pool filter: contest_date >= 2024-09-01 and starter_code
    present. Stratified proportional by difficulty x platform; problems
    whose tests cannot be constructed are skipped with a recorded
    reason and backfilled from the remaining seeded pool.
    """
    candidates = []
    for row in rows:
        date = str(row.get("contest_date", ""))[:10]
        if date < "2024-09-01":
            continue
        if not str(row.get("starter_code") or "").strip():
            continue
        candidates.append(row)

    def stratum(row):
        return f"{row.get('difficulty') or 'unknown'}|{row.get('platform') or 'unknown'}"

    initial = stratified_proportional(candidates, stratum, total, seed=seed)
    selected_ids = {id(row) for row in initial}
    backfill_pool = [row for row in candidates if id(row) not in selected_ids]
    rng = random.Random(seed)
    rng.shuffle(backfill_pool)

    items: list[dict] = []
    skips: list[dict] = []

    def try_add(row) -> bool:
        func_name, tests, reason = parse_lcb_tests(row)
        qid = str(row.get("question_id") or row.get("id") or "unknown")
        if reason:
            skips.append({"id": qid, "reason": reason})
            return False
        prompt = (
            f"{str(row.get('question_content', '')).strip()}\n\n"
            "Complete the function in the starter code below. "
            "Return your solution as a single ```python code block.\n\n"
            f"```python\n{str(row.get('starter_code', '')).rstrip()}\n```"
        )
        items.append(
            _item(
                f"lcb_{qid}",
                "lcb_latest60",
                prompt,
                func_name,
                {
                    "category": row.get("difficulty") or "unknown",
                    "platform": row.get("platform") or "unknown",
                    "difficulty": row.get("difficulty") or "unknown",
                    "contest_date": str(row.get("contest_date", ""))[:10],
                    "func_name": func_name,
                    "tests": tests,
                },
                CAPS["lcb_latest60"],
            )
        )
        return True

    for row in initial:
        if len(items) >= total:
            break
        try_add(row)
    for row in backfill_pool:
        if len(items) >= total:
            break
        try_add(row)
    return items, skips


def items_from_humaneval_rows(rows: list[dict], total: int = 80, seed: int = SEED) -> list[dict]:
    chosen = seeded_sample(rows, total, seed=seed)
    items = []
    for row in chosen:
        source_prompt = str(row.get("prompt", ""))
        prompt = (
            "Complete the following Python function. Return your code in a "
            "single ```python code block.\n\n"
            f"```python\n{source_prompt.rstrip()}\n```"
        )
        items.append(
            _item(
                row.get("task_id", "unknown"),
                "humanevalplus_80",
                prompt,
                row.get("entry_point"),
                {
                    "source_prompt": source_prompt,
                    "test": str(row.get("test", "")),
                    "entry_point": row.get("entry_point"),
                },
                CAPS["humanevalplus_80"],
            )
        )
    return items


def _ifbench_prefix(meta: dict) -> str:
    ids = meta.get("instruction_id_list") or []
    if ids:
        return str(ids[0]).split(":")[0] or "unknown"
    return "unknown"


def items_from_ifbench_rows(rows: list[dict], total: int = 100, min_per: int = 8, seed: int = SEED) -> list[dict]:
    def key_fn(row):
        ids = row.get("instruction_id_list") or []
        return str(ids[0]).split(":")[0] if ids else "unknown"

    chosen = select_with_min_per_category(rows, key_fn, total, min_per, seed=seed)
    items = []
    for row in chosen:
        meta = {
            "key": row.get("key"),
            "instruction_id_list": list(row.get("instruction_id_list") or []),
            "kwargs": copy.deepcopy(row.get("kwargs") or []),
            "category": key_fn(row),
        }
        items.append(
            _item(
                f"ifbench_{row.get('key', 'unknown')}",
                "ifbench_100",
                str(row.get("prompt", "")),
                None,
                meta,
                CAPS["ifbench_100"],
            )
        )
    return items


def _bfcl_user_text(question) -> str:
    if isinstance(question, str):
        return question
    if isinstance(question, list):
        conversation = question
        if question and isinstance(question[0], list):
            conversation = question[0]
        parts = []
        for turn in conversation:
            if isinstance(turn, dict):
                if turn.get("role") in (None, "user"):
                    parts.append(str(turn.get("content", "")))
            elif isinstance(turn, str):
                parts.append(turn)
        return "\n".join(p for p in parts if p).strip()
    return str(question or "")


def items_from_bfcl_rows(
    category_rows: dict, ground_truth_by_id: dict, counts: dict | None = None, seed: int = SEED
) -> list[dict]:
    counts = counts or BFCL_COUNTS
    items = []
    for category in ("simple_python", "multiple", "irrelevance"):
        rows = category_rows.get(category) or []
        chosen = seeded_sample(rows, counts.get(category, 0), seed=seed)
        for row in chosen:
            row_id = str(row.get("id", "unknown"))
            functions = row.get("function") or row.get("functions") or []
            user_text = _bfcl_user_text(row.get("question"))
            prompt = (
                "Available functions:\n"
                f"{json.dumps(functions)}\n\n"
                f"User request: {user_text}\n\n"
                "Respond with ONLY a JSON list of function calls, for example "
                '[{"name": "function_name", "arguments": {"arg": value}}]. '
                "If none of the available functions is appropriate for the "
                "request, respond with [] and nothing else."
            )
            ground_truth = ground_truth_by_id.get(row_id)
            if ground_truth is None:
                if category != "irrelevance":
                    raise KeyError(
                        f"missing BFCL ground truth for {row_id} ({category}); "
                        "question/answer file mismatch in gorilla clone"
                    )
                ground_truth = []  # irrelevance: no call is correct
            items.append(
                _item(
                    row_id,
                    "bfcl_lite_100",
                    prompt,
                    ground_truth,
                    {"category": category},
                    CAPS["bfcl_lite_100"],
                )
            )
    return items


# --------------------------------------------------------------------------
# BFCL file discovery in a gorilla clone
# --------------------------------------------------------------------------

_BFCL_KNOWN_LAYOUTS = [
    "berkeley-function-call-leaderboard/bfcl_eval/data/BFCL_v4_{cat}.json",
    "berkeley-function-call-leaderboard/bfcl_eval/data/BFCL_v3_{cat}.json",
    "berkeley-function-call-leaderboard/data/BFCL_v4_{cat}.json",
    "berkeley-function-call-leaderboard/data/BFCL_v3_{cat}.json",
    "berkeley-function-calling-leaderboard/data/BFCL_v4_{cat}.json",
    "berkeley-function-calling-leaderboard/data/BFCL_v3_{cat}.json",
    "data/BFCL_v4_{cat}.json",
    "data/BFCL_v3_{cat}.json",
    "BFCL_v4_{cat}.json",
    "BFCL_v3_{cat}.json",
]


def find_bfcl_file(gorilla_repo, category: str) -> Path:
    """Locate a BFCL question file in a gorilla clone (v4/v3 layouts)."""
    repo = Path(gorilla_repo) if gorilla_repo else None
    if repo is None or not repo.is_dir():
        raise FileNotFoundError(
            f"gorilla repo not found for BFCL category {category!r}: {gorilla_repo!r} "
            "(pass --gorilla-repo pointing at a ShishirPatil/gorilla clone)"
        )
    for layout in _BFCL_KNOWN_LAYOUTS:
        candidate = repo / layout.format(cat=category)
        if candidate.is_file():
            return candidate
    globbed = [
        p
        for p in repo.rglob(f"*_{category}.json")
        if "possible_answer" not in p.parts and "unused_datasets" not in p.parts
    ]
    if globbed:
        globbed.sort(key=lambda p: (0 if "_v4_" in p.name else 1, str(p)))
        return globbed[0]
    raise FileNotFoundError(
        f"no BFCL file for category {category!r} under {repo} "
        f"(searched known v4/v3 layouts and **/*_{category}.json)"
    )


def _find_bfcl_answer_file(question_file: Path) -> Path | None:
    candidate = question_file.parent / "possible_answer" / question_file.name
    if candidate.is_file():
        return candidate
    return None


def _read_jsonl_rows(path: Path) -> list[dict]:
    text = path.read_text(encoding="utf-8")
    stripped = text.strip()
    if stripped.startswith("["):
        try:
            value = json.loads(stripped)
            if isinstance(value, list):
                return [row for row in value if isinstance(row, dict) and row]
        except ValueError:
            pass
    return [
        row
        for row in (json.loads(line) for line in text.splitlines() if line.strip())
        if isinstance(row, dict) and row
    ]


# --------------------------------------------------------------------------
# Loaders (each isolated by the runner; failures recorded, never silent)
# --------------------------------------------------------------------------

def load_mmlu_pro(ctx: dict) -> list[dict]:
    rows = _load_hf_rows(ctx, "TIGER-Lab/MMLU-Pro", None, "test")
    return items_from_mmlu_rows(rows, total=180, seed=ctx.get("seed", SEED))


def load_gpqa(ctx: dict) -> list[dict]:
    try:
        rows = _load_hf_rows(ctx, "Idavidrein/gpqa", "gpqa_diamond", "train")
    except BenchmarkSkipped:
        raise
    except Exception as exc:  # noqa: BLE001 - gated/no-token is the expected mode
        raise BenchmarkSkipped(
            "skipped_gated", f"{type(exc).__name__}: {exc}"
        ) from exc
    return items_from_gpqa_rows(rows, seed=ctx.get("seed", SEED))


def load_gsm8k(ctx: dict) -> list[dict]:
    rows = _load_hf_rows(ctx, "openai/gsm8k", "main", "test")
    return items_from_gsm_rows(rows, total=60, seed=ctx.get("seed", SEED))


def load_aime2026(ctx: dict) -> list[dict]:
    rows = _load_hf_rows(ctx, "MathArena/aime_2026", None, "train")
    return items_from_competition_rows(rows, "aime2026_30")


def load_hmmt(ctx: dict) -> list[dict]:
    rows = _load_hf_rows(ctx, "MathArena/hmmt_feb_2026", None, "train")
    return items_from_competition_rows(rows, "hmmt_feb2026_33")


LCB_STREAM_TARGET = 180  # candidates collected newest-first before stopping


def _trim_lcb_row(row: dict) -> dict:
    """Keep only needed LCB fields; cap private tests at the first 2.

    Raw rows carry huge private_test_cases blobs (the six release
    jsonl files total ~4.5 GB); trimming on collection bounds memory.
    """
    trimmed = {
        key: row.get(key)
        for key in (
            "question_title", "question_content", "platform", "question_id",
            "contest_id", "contest_date", "starter_code", "difficulty",
            "public_test_cases", "metadata",
        )
    }
    private = _decode_lcb_private_safe(row.get("private_test_cases"))
    trimmed["private_test_cases"] = json.dumps(private[:2]) if private else ""
    return trimmed


def _stream_lcb_rows(revision: str, target: int = LCB_STREAM_TARGET):
    """Stream LCB release jsonls newest-first; return (candidates, errors).

    Files are read line-by-line from the pinned revision URL (nothing
    is stored on disk), filtered to contest_date >= 2024-09-01 with a
    starter_code, and collection stops at `target` candidates -- the
    six files total ~4.5 GB, and the newest files hold the latest
    contests this benchmark is named for. Deterministic for a given
    revision/file order.
    """
    import urllib.request

    ref = revision if revision and revision != "unknown" else "main"
    candidates: list[dict] = []
    errors: list[str] = []
    for filename in (
        "test6.jsonl", "test5.jsonl", "test4.jsonl",
        "test3.jsonl", "test2.jsonl", "test.jsonl",
    ):
        if len(candidates) >= target:
            break
        url = (
            "https://huggingface.co/datasets/livecodebench/"
            f"code_generation_lite/resolve/{ref}/{filename}"
        )
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "lorallm-frontier-lite"})
            with urllib.request.urlopen(request, timeout=120) as response:
                for raw_line in response:
                    if not raw_line.strip():
                        continue
                    try:
                        row = json.loads(raw_line)
                    except ValueError:
                        continue
                    if str(row.get("contest_date", ""))[:10] < "2024-09-01":
                        continue
                    if not str(row.get("starter_code") or "").strip():
                        continue
                    candidates.append(_trim_lcb_row(row))
                    if len(candidates) >= target:
                        break
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{filename}: {type(exc).__name__}: {exc}")
            if candidates:
                break
    return candidates, errors


def _load_lcb_rows(ctx: dict) -> list[dict]:
    revision = _hf_revision("livecodebench/code_generation_lite")
    _register_revision(ctx, "livecodebench/code_generation_lite", revision)
    attempts = []
    candidates, stream_errors = _stream_lcb_rows(revision)
    if candidates:
        if stream_errors:
            attempts.append("stream stopped early: " + "; ".join(stream_errors))
        return candidates
    attempts.extend(f"stream: {e}" for e in stream_errors)
    try:
        from datasets import load_dataset

        dataset = load_dataset("livecodebench/code_generation_lite", split="test")
        rows = [_trim_lcb_row(dict(row)) for row in dataset]
        if rows:
            return rows
        attempts.append("load_dataset returned no rows")
    except Exception as exc:  # noqa: BLE001 - script datasets unsupported in new datasets
        attempts.append(f"load_dataset: {type(exc).__name__}: {exc}")
    try:
        from huggingface_hub import hf_hub_download

        rows = []
        for filename in (
            "test6.jsonl", "test5.jsonl", "test4.jsonl",
            "test3.jsonl", "test2.jsonl", "test.jsonl",
        ):
            path = hf_hub_download(
                "livecodebench/code_generation_lite", filename, repo_type="dataset"
            )
            for row in _read_jsonl_rows(Path(path)):
                if str(row.get("contest_date", ""))[:10] >= "2024-09-01" and str(
                    row.get("starter_code") or ""
                ).strip():
                    rows.append(_trim_lcb_row(row))
                if len(rows) >= LCB_STREAM_TARGET:
                    break
            if len(rows) >= LCB_STREAM_TARGET:
                break
        if not rows:
            raise RuntimeError("jsonl fallback returned no candidate rows")
        return rows
    except Exception as exc:  # noqa: BLE001
        attempts.append(f"hf_hub_download jsonl: {type(exc).__name__}: {exc}")
    raise RuntimeError("could not load LiveCodeBench rows (" + "; ".join(attempts) + ")")


def load_lcb(ctx: dict) -> list[dict]:
    rows = _load_lcb_rows(ctx)
    items, skips = items_from_lcb_rows(rows, total=60, seed=ctx.get("seed", SEED))
    if skips:
        ctx.setdefault("loader_skips", {})["lcb_latest60"] = skips
    return items


def load_humanevalplus(ctx: dict) -> list[dict]:
    rows = _load_hf_rows(ctx, "evalplus/humanevalplus", None, "test")
    return items_from_humaneval_rows(rows, total=80, seed=ctx.get("seed", SEED))


def load_ifbench(ctx: dict) -> list[dict]:
    rows = _load_hf_rows(ctx, "allenai/IFBench_test", None, "train")
    repo = ctx.get("ifbench_repo")
    if repo:
        _register_revision(ctx, "allenai/IFBench", _git_revision(repo))
    return items_from_ifbench_rows(rows, total=100, seed=ctx.get("seed", SEED))


def load_bfcl(ctx: dict) -> list[dict]:
    repo = ctx.get("gorilla_repo")
    if repo:
        _register_revision(ctx, "ShishirPatil/gorilla", _git_revision(repo))
    category_rows: dict[str, list[dict]] = {}
    ground_truth_by_id: dict[str, list] = {}
    for category in ("simple_python", "multiple", "irrelevance"):
        question_file = find_bfcl_file(repo, category)
        category_rows[category] = _read_jsonl_rows(question_file)
        answer_file = _find_bfcl_answer_file(question_file)
        if answer_file is not None:
            for row in _read_jsonl_rows(answer_file):
                ground_truth_by_id[str(row.get("id"))] = row.get("ground_truth") or []
        elif category != "irrelevance":
            raise FileNotFoundError(
                f"BFCL possible_answer file missing for {category} "
                f"(expected {question_file.parent / 'possible_answer' / question_file.name})"
            )
    return items_from_bfcl_rows(
        category_rows, ground_truth_by_id, seed=ctx.get("seed", SEED)
    )


LOADERS = {
    "mmlu_pro_180": load_mmlu_pro,
    "gpqa_diamond_full198": load_gpqa,
    "gsm8k_canary_60": load_gsm8k,
    "aime2026_30": load_aime2026,
    "hmmt_feb2026_33": load_hmmt,
    "lcb_latest60": load_lcb,
    "humanevalplus_80": load_humanevalplus,
    "ifbench_100": load_ifbench,
    "bfcl_lite_100": load_bfcl,
}


def load_all_benchmarks(names: list[str], ctx: dict, loader_map: dict | None = None):
    """Run every loader in isolation. Returns (loaded, skipped, loader_skips)."""
    loader_map = loader_map or LOADERS
    loaded: dict[str, list[dict]] = {}
    skipped: dict[str, str] = {}
    for name in names:
        loader = loader_map.get(name)
        if loader is None:
            skipped[name] = f"unknown_benchmark: {name!r} not in suite"
            continue
        try:
            items = loader(ctx)
        except BenchmarkSkipped as exc:
            skipped[name] = f"{exc.code}: {exc}"
            continue
        except Exception as exc:  # noqa: BLE001 - one bad loader never kills the suite
            if name == "gpqa_diamond_full198":
                skipped[name] = f"skipped_gated: {type(exc).__name__}: {exc}"
            else:
                skipped[name] = f"load_failed: {type(exc).__name__}: {exc}"
            continue
        loaded[name] = items
    loader_skips = ctx.get("loader_skips") or {}
    return loaded, skipped, loader_skips


# --------------------------------------------------------------------------
# Model loading / generation (HF transformers, greedy; Unsloth fallback)
# --------------------------------------------------------------------------

def resolve_base(cli_base: str | None) -> str:
    """--base > LORALLM_BASE env > benchmark_v8.BASE; fail loud when unset."""
    if cli_base:
        return str(cli_base)
    if os.environ.get("LORALLM_BASE"):
        return os.environ["LORALLM_BASE"]
    if _benchmark_v8 is not None and getattr(_benchmark_v8, "BASE", None):
        return str(_benchmark_v8.BASE)
    if BASE:
        return str(BASE)
    raise RuntimeError(
        "no base model: pass --base <snapshot-or-id> or set LORALLM_BASE "
        "(e.g. the Huihui-Qwen3.5-4B-abliterated snapshot); there is no "
        "silent default base"
    )


def _lora_b_abs_sums(model) -> list[float]:
    """Absolute-parameter sums of every lora_B matrix (adapter-alive probe)."""
    sums: list[float] = []
    for name, param in model.named_parameters():
        if "lora_B" not in name:
            continue
        tensor = param.detach() if hasattr(param, "detach") else param
        sums.append(float(tensor.abs().float().sum()))
    return sums


def _assert_adapter_loaded(model) -> None:
    """Fail fast if a LoRA adapter silently failed to load.

    PEFT only warns on missing adapter keys; with B left at zero-init the
    adapter is an exact identity and every downstream score secretly
    re-measures the base model (frontier-control, 2026-12-10).
    """
    sums = _lora_b_abs_sums(model)
    if not sums:
        raise RuntimeError("adapter load produced no lora_B parameters")
    if max(sums) <= 0.0:
        raise RuntimeError(
            "adapter load left all lora_B at zero (identity adapter); "
            "checkpoint keys did not match the wrapped model"
        )
    nonzero = sum(1 for s in sums if s > 0.0)
    frac = nonzero / len(sums)
    if frac < 0.99:
        raise RuntimeError(
            f"adapter load partial: only {nonzero}/{len(sums)} lora_B "
            f"tensors nonzero ({frac:.1%}); expected >=99% — refusing to "
            "score a partially-loaded adapter"
        )


def _load_with_transformers(base: str, adapter: str | None):
    import warnings

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(base)
    model = AutoModelForCausalLM.from_pretrained(
        base, dtype=torch.bfloat16, device_map="auto"
    )
    if adapter:
        from peft import PeftModel

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model = PeftModel.from_pretrained(model, str(adapter))
        missing = [
            str(w.message) for w in caught
            if "missing adapter keys" in str(w.message)
        ]
        if missing:
            raise RuntimeError(
                "PEFT missing adapter keys (transformers path): "
                f"{missing[0][:200]}"
            )
        _assert_adapter_loaded(model)
    model.eval()
    return model, tok


def _load_with_unsloth(base: str, adapter: str | None, max_seq_len: int = 2048,
                       load_in_4bit: bool = False):
    import torch
    from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
    from safetensors.torch import load_file
    from unsloth import FastLanguageModel

    load_kwargs: dict = {
        "max_seq_length": max_seq_len, "dtype": torch.bfloat16,
        "load_in_4bit": load_in_4bit,
    }
    if not load_in_4bit:
        # bf16 eval on a large GPU (Kaggle T4): auto-offload as before.
        # 4-bit eval targets small local GPUs, where the training-oriented
        # offload reservation is infeasible even though 4-bit weights fit.
        load_kwargs["offload_layers"] = "auto"
    model, tok = FastLanguageModel.from_pretrained(str(base), **load_kwargs)
    if adapter:
        cfg = LoraConfig.from_pretrained(str(adapter))
        model = get_peft_model(model, cfg)
        state = load_file(str(Path(adapter) / "adapter_model.safetensors"))
        set_peft_model_state_dict(model, state)
        _assert_adapter_loaded(model)
    model.eval()
    return model, tok


def load_model_for_eval(base: str, adapter: str | None, max_seq_len: int = 2048,
                        load_in_4bit: bool = False):
    """Load a bf16 (or 4-bit) model + optional PEFT adapter for eval.

    With an adapter (or a 4-bit request), the Unsloth path goes first:
    our checkpoints are Unsloth-trained (keys carry ``language_model``
    and no ``.default``), and transformers' PeftModel.from_pretrained
    warns "missing adapter keys" instead of failing, silently
    evaluating the untuned base. Mirrors benchmark_v8.load_adapter_model
    (proven on checkpoint-1750). Base-only bf16 keeps the proven stock
    transformers path first, with Unsloth as fallback. Either way,
    _assert_adapter_loaded guards against a silent identity adapter.
    """
    if adapter or load_in_4bit:
        attempts = (
            lambda: _load_with_unsloth(base, adapter, max_seq_len, load_in_4bit),
            lambda: _load_with_transformers(base, adapter),
        )
    else:
        attempts = (
            lambda: _load_with_transformers(base, adapter),
            lambda: _load_with_unsloth(base, adapter, max_seq_len, load_in_4bit),
        )
    errors: list[str] = []
    for attempt in attempts:
        try:
            return attempt()
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{type(exc).__name__}: {exc}")
    raise RuntimeError("model load failed: " + "; ".join(errors))


def _clean_generation(text: str) -> str:
    text = text.split("<|im_start|>")[0]
    stripped = text.lstrip()
    while stripped.startswith("</think>"):
        stripped = stripped[len("</think>"):].lstrip()
    return stripped.strip()


def generate_texts(model, tok, prompts: list[str], max_new: int, batch_size: int,
                   max_seq_len: int = 2048):
    """Greedy batched generation with left padding.

    Returns [(text, hit_cap)] aligned with prompts. Prompt truncation
    (only when a prompt would exceed the budget) is from the left so
    the empty-think suffix always survives.
    """
    import torch

    tokenizer = getattr(tok, "tokenizer", tok)
    tokenizer.padding_side = "left"
    tokenizer.truncation_side = "left"
    if getattr(tokenizer, "pad_token_id", None) is None:
        tokenizer.pad_token = tokenizer.eos_token
    pad_token_id = tokenizer.pad_token_id or tokenizer.eos_token_id
    # Respect the model's configured EOS id(s) (config eos may differ
    # from the tokenizer's, per the G0 tokenizer checks) plus tokenizer EOS.
    eos_ids = set()
    gen_cfg_eos = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
    for value in (gen_cfg_eos, tokenizer.eos_token_id):
        if isinstance(value, (list, tuple)):
            eos_ids.update(int(v) for v in value if v is not None)
        elif value is not None:
            eos_ids.add(int(value))
    device = next(model.parameters()).device
    budget = max(max_seq_len - int(max_new), 128)
    results: list[tuple[str, bool]] = []
    for start in range(0, len(prompts), max(1, batch_size)):
        batch = prompts[start:start + max(1, batch_size)]
        enc = tokenizer(
            batch, add_special_tokens=False, padding=True,
            truncation=True, max_length=budget, return_tensors="pt",
        )
        input_ids = enc["input_ids"].to(device)
        attention_mask = enc["attention_mask"].to(device)
        with torch.no_grad():
            out = model.generate(
                input_ids,
                attention_mask=attention_mask,
                max_new_tokens=int(max_new),
                do_sample=False,
                eos_token_id=sorted(eos_ids) if eos_ids else tokenizer.eos_token_id,
                pad_token_id=pad_token_id,
            )
        width = input_ids.shape[1]
        for row in out:
            generated = row[width:]
            first_eos = None
            for pos, token_id in enumerate(generated.tolist()):
                if token_id in eos_ids:
                    first_eos = pos
                    break
            effective = generated[:first_eos] if first_eos is not None else generated
            hit_cap = len(effective) >= int(max_new)
            text = tokenizer.decode(generated, skip_special_tokens=True)
            results.append((_clean_generation(text), hit_cap))
    return results


# --------------------------------------------------------------------------
# Scoring / aggregation
# --------------------------------------------------------------------------

def grade_item(item: dict, output: str, ctx: dict | None = None):
    """(correct, parsed) for one generated output under item['benchmark']."""
    ctx = ctx or {}
    benchmark = item.get("benchmark")
    expected = item.get("expected")
    meta = item.get("meta") or {}
    if benchmark in ("mmlu_pro_180", "gpqa_diamond_full198"):
        got = extract_mcq_letter(output or "")
        return (got is not None and got == str(expected).upper()), got is not None
    if benchmark == "gsm8k_canary_60":
        return grade_gsm(output or "", expected), extract_gsm_number(output or "") is not None
    if benchmark in ("aime2026_30", "hmmt_feb2026_33"):
        parsed = extract_boxed(output or "") is not None
        return grade_competition(output or "", expected), parsed
    if benchmark == "lcb_latest60":
        code = extract_code_block(output or "")
        parsed = bool(code.strip())
        return bool(parsed and grade_lcb_output(output or "", meta)), parsed
    if benchmark == "humanevalplus_80":
        code = extract_code_block(output or "")
        parsed = bool(code.strip())
        return bool(parsed and grade_humaneval_output(output or "", meta)), parsed
    if benchmark == "ifbench_100":
        grader = ctx.get("ifbench_grader")
        parsed = bool((output or "").strip())
        if not parsed or grader is None:
            return False, parsed
        try:
            return bool(grader(item, output)), parsed
        except Exception:  # noqa: BLE001 - verifier exception = not followed
            return False, parsed
    if benchmark == "bfcl_lite_100":
        calls = parse_bfcl_calls(output or "")
        return grade_bfcl(calls, expected), calls is not None
    return bool((output or "").strip()), bool((output or "").strip())


def summarize_records(records: list[dict]) -> dict:
    """Aggregate per-item records into the output benchmark block."""
    n = len(records)
    correct = sum(1 for r in records if r["correct"])
    parsed = sum(1 for r in records if r["parsed"])
    truncated = sum(1 for r in records if r.get("truncated") or not r["parsed"])
    rate = correct / n if n else 0.0
    lo, hi = wilson_ci(rate, n)
    per_category: dict[str, dict] = {}
    grouped: dict[str, list[dict]] = defaultdict(list)
    for record in records:
        if record.get("category") is not None:
            grouped[str(record["category"])].append(record)
    for category in sorted(grouped):
        rows = grouped[category]
        cat_correct = sum(1 for r in rows if r["correct"])
        per_category[category] = {
            "n": len(rows),
            "correct": cat_correct,
            "rate": cat_correct / len(rows) if rows else 0.0,
        }
    samples = [
        {"id": r["id"], "output": str(r.get("output", ""))[:400]}
        for r in records
        if not r["correct"]
    ][:5]
    return {
        "n": n,
        "parsed": parsed,
        "truncated_or_unparseable": truncated,
        "correct": correct,
        "rate": rate,
        "wilson_ci": [lo, hi],
        "per_category": per_category,
        "samples": samples,
    }


def run_benchmark(model, tok, name: str, items: list[dict], ctx: dict,
                  batch_size: int | None = None, max_seq_len: int = 2048,
                  thinking: bool = False) -> dict:
    prompts = [render_prompt(item["prompt"], thinking=thinking) for item in items]
    cap = int(items[0]["cap"]) if items else CAPS.get(name, 192)
    if thinking:
        # Reasoning traces need room beyond the non-thinking caps.
        cap = max(cap * 2, 1536)
    effective_batch = batch_size or BATCH_SIZES.get(name, DEFAULT_BATCH_SIZE)
    generated = generate_texts(model, tok, prompts, cap, effective_batch,
                               max_seq_len=max_seq_len) if items else []
    records = []
    for item, (output, hit_cap) in zip(items, generated):
        correct, parsed = grade_item(item, output, ctx)
        records.append(
            {
                "id": item["id"],
                "category": (item.get("meta") or {}).get("category"),
                "correct": correct,
                "parsed": parsed,
                "truncated": hit_cap,
                "output": output,
            }
        )
    return summarize_records(records)


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def main(argv: list[str] | None = None) -> dict:
    started_at = _utc_now()
    start_time = time.time()
    parser = argparse.ArgumentParser(description="Frontier-lite benchmark runner (G3).")
    parser.add_argument("--base", default=None,
                        help="base model snapshot path or HF id (or LORALLM_BASE env)")
    parser.add_argument("--adapter", default=None, help="optional PEFT adapter dir")
    parser.add_argument("--out", default="frontier_lite.json")
    parser.add_argument("--benchmarks", default=",".join(ALL_BENCHMARKS),
                        help="comma-separated benchmark names (default: all)")
    parser.add_argument("--ifbench-repo", default=None,
                        help="local allenai/IFBench clone (for verifiers)")
    parser.add_argument("--gorilla-repo", default=None,
                        help="local ShishirPatil/gorilla clone (for BFCL data)")
    parser.add_argument("--max-seq-len", type=int, default=2048)
    parser.add_argument("--load-4bit", action="store_true",
                        help="load base in 4-bit (local smoke tests only; "
                        "official gate runs stay bf16)")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--thinking", action="store_true",
                        help="thinking regime: open <think> rendering + larger "
                        "generation caps (paired comparisons only; results are "
                        "not comparable to the non-thinking stock floor)")
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args(argv)

    names = [n.strip() for n in str(args.benchmarks).split(",") if n.strip()]
    ctx = _new_ctx(
        seed=args.seed,
        ifbench_repo=args.ifbench_repo,
        gorilla_repo=args.gorilla_repo,
    )
    loaded, skipped, loader_skips = load_all_benchmarks(names, ctx)

    # IFBench: resolve verifiers before spending generation on it.
    if "ifbench_100" in loaded:
        grader, errors, mode = load_ifbench_grader(args.ifbench_repo)
        if grader is None:
            skipped["ifbench_100"] = (
                "skipped_import: could not import IFBench verifiers from "
                f"{args.ifbench_repo!r} (" + "; ".join(errors) + ")"
            )
            del loaded["ifbench_100"]
        else:
            ctx["ifbench_grader"] = grader
            ctx["ifbench_grader_mode"] = mode

    model_id = None
    results: dict[str, dict] = {}
    runnable = [name for name in names if name in loaded]
    if runnable:
        model_id = resolve_base(args.base)
        effective_seq_len = max(args.max_seq_len, 4096) if args.thinking else args.max_seq_len
        model, tok = load_model_for_eval(
            model_id, args.adapter, effective_seq_len,
            load_in_4bit=args.load_4bit,
        )
        for name in runnable:
            stats = run_benchmark(
                model, tok, name, loaded[name], ctx,
                batch_size=args.batch_size, max_seq_len=effective_seq_len,
                thinking=args.thinking,
            )
            if loader_skips.get(name):
                stats["loader_skips"] = loader_skips[name]
            results[name] = stats
            lo, hi = stats["wilson_ci"]
            print(
                f"{name}: rate {stats['rate']:.3f} CI95 [{lo:.3f}, {hi:.3f}] "
                f"n={stats['n']} correct={stats['correct']} parsed={stats['parsed']}"
            )
    else:
        model_id = args.base or os.environ.get("LORALLM_BASE") or "unknown"

    manifest = {
        name: sorted(item["id"] for item in loaded.get(name, []))
        for name in names
        if name in loaded
    }
    # GPQA manifest ids are already sha256 hashes (see items_from_gpqa_rows);
    # question text never enters the output.
    output = {
        "header": {
            "model_id": model_id,
            "adapter": args.adapter,
            "decoding": "greedy",
            "thinking": bool(args.thinking),
            "caps": {name: CAPS[name] for name in names if name in CAPS},
            "dataset_revisions": dict(ctx.get("revisions") or {}),
            "started": started_at,
            "finished": _utc_now(),
            "wall_seconds": round(time.time() - start_time, 3),
        },
        "benchmarks": results,
        "skipped": skipped,
        "manifest": manifest,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(output, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"wrote {out_path} (wall {output['header']['wall_seconds']}s)")
    return output


if __name__ == "__main__":
    main()
