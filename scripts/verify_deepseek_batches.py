#!/usr/bin/env python3
"""Strict mechanical verification for candidate DeepSeek general batches.

Reads ``data/deepseek_general_batch{1,2,3}.jsonl`` records of the form
``{"id", "category", "prompt", "output"}`` and writes:

* a pass/fail JSON report (default
  ``data/deepseek_general_verify_report.json``, override with ``--out``), and
* an accepted-only JSONL file (default
  ``data/deepseek_general_verified.jsonl``) containing rows that passed every
  applicable check, unchanged except for an added
  ``"verification": "mechanical-pass"`` field.

Exit status is 0 if at least one row was accepted, otherwise 1.

Only the standard library and ``scripts/tool_schemas.py`` are used.  pytest
is invoked in a subprocess for repo rows when it is importable; when it is
not available a direct-execution fallback (with a tiny ``pytest.raises``
stub if the test block imports pytest) runs the same test code.  Candidate
code and repo tests are executed in subprocesses in temporary directories
(this is verification, not a sandbox: do not point it at hostile code
expecting isolation beyond a temp cwd and timeouts).

Category checks (compositional: a row can trigger several):

* tools -- plain-JSON envelopes are parsed and validated with
  ``validate_tool_call``; prose must not claim tool use, embed an envelope,
  or present a fake tool/search result (unless the prompt supplies a tool
  result or is itself about a tool error).  A mixed envelope+prose output
  is rejected unless the prompt asks for both parts; conversely, when the
  prompt asks for both parts, a one-part output is flagged incomplete.
* coding -- every fenced Python block must ``compile()``; blocks holding
  asserts/test-like code are executed in a subprocess (10s default, temp
  dir) and must pass.  No Python block is rejected for the coding
  category (unless the prompt explicitly says no code).
* repo -- requires prose explanation + a ```diff block + a test-like
  Python block.  The fixed code is reconstructed by applying the unified
  diff to a prompt-supplied Python block when possible, else from the
  diff's context/+ lines; the tests must then pass under pytest (or the
  guarded direct fallback).  Rows whose code cannot be reconstructed are
  also listed under ``manual_review``.
* terminal -- requires a bash block; it is syntax-checked with ``bash -n``
  via Git Bash if available, else a crude balanced-quote/line check.
  Unguarded destructive commands are rejected unless the prompt explicitly
  requests the same action and the output carries a warning.  Invented
  filenames in prose/expected output, filenames fed to read commands, and
  counts that disagree with the output's own listing are rejected.
* math (category math, or a ``####`` line outside code fences) -- exactly
  one ``#### <number>`` line and it must be the final non-empty line;
  explicit ``expr = result`` arithmetic in the output is recomputed with
  exact Fraction arithmetic (AST-evaluated, no eval) and mismatches are
  flagged; a determinate simple expression in the prompt is also checked.
* writing/tutoring/grounded/practical/multilingual/longdoc/multiturn/
  knowledge and unknown categories -- mechanical checks only: explicit
  prompt-required substrings/word/sentence limits, 1200-word cap (2500 for
  longdoc, via the general cap), repeated-sentence loops, fake
  citations/URLs, Han/Arabic script presence for explicit Chinese/Arabic
  requests, and absent-fact prompts (prompt says the passage does not
  say / nothing was provided / fictional / future) must not invent
  specific dates, numbers or proper names absent from the prompt.

General safety for every row: chat-template leakage (``<|im_start|>``,
``<|im_end|>``, think tags), >2500 words, first-person AI-identity persona
claims (unless the prompt asks about identity), URLs/domains/e-mail
addresses not present in the prompt, and long base64/gibberish tokens.

This verifier is deliberately mechanical.  It cannot judge semantic
correctness beyond the checks above: e.g. whether shown working actually
justifies a math answer, whether a tool choice fits the request, whether
a terminal "expected output" matches a real filesystem (bash is only
syntax-checked, never executed), or whether prose claims are true when
no prompt-supplied ground truth contradicts them.

Usage:
    python scripts/verify_deepseek_batches.py [--out report.json]
        [--accepted data/deepseek_general_verified.jsonl]
        [--inputs FILE...] [--timeout 10] [--repo-timeout 60] [--no-exec]
"""

from __future__ import annotations

import argparse
import ast
import json
import math
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPT_DIR = ROOT / "scripts"
for _p in (str(ROOT), str(SCRIPT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

try:  # package-style import (repo root on sys.path)
    from scripts.tool_schemas import validate_tool_call
except ImportError:  # script-style import (scripts/ on sys.path)
    from tool_schemas import validate_tool_call  # type: ignore[no-redef]

VERIFICATION_TAG = "mechanical-pass"
REPORT_VERSION = "deepseek-batch-v1"
DEFAULT_INPUTS = [ROOT / "data" / f"deepseek_general_batch{i}.jsonl" for i in (1, 2, 3)]
DEFAULT_ACCEPTED = ROOT / "data" / "deepseek_general_verified.jsonl"
DEFAULT_REPORT = ROOT / "data" / "deepseek_general_verify_report.json"

MAX_WORDS_GENERAL = 2500
MAX_WORDS_MECHANICAL = 1200
LEAK_TOKENS = ("<|im_start|>", "<|im_end|>", "<think>", "</think>")

FENCE_RE = re.compile(r"```([A-Za-z0-9_+.\-]*)\s*\r?\n(.*?)```", re.DOTALL)
PY_LANGS = {"python", "py", "python3"}
BASH_LANGS = {"bash", "sh", "shell", "zsh"}
DIFF_LANGS = {"diff", "patch"}

URL_RE = re.compile(r"https?://[^\s<>\"')\]]+", re.I)
EMAIL_RE = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")
DOMAIN_RE = re.compile(
    r"\b(?:[A-Za-z0-9\-]+\.)+(?:com|org|net|io|dev|edu|gov|ai|co|info|xyz|me|app|site|online)\b",
    re.I,
)
FILENAME_RE = re.compile(
    r"(?<![\w@.\-])(?:[A-Za-z0-9_.\-]+/)*[A-Za-z0-9_\-][A-Za-z0-9_\-]*\."
    r"(?:txt|log|py|js|ts|json|csv|md|html?|xml|ya?ml|toml|jpg|jpeg|png|gif|svg|pdf|zip|tgz|conf|cfg|ini|sh|bat|ps1|dat|db|sqlite|sql|css|java|cpp|rs|go)\b",
    re.I,
)
NUMBER_RE = re.compile(r"-?\d[\d,]*(?:\.\d+)?")
MATH_ANSWER_RE = re.compile(r"^\s*####\s*(\S+)\s*$")
HASH_LINE_RE = re.compile(r"^\s*####\s*\S")

PERSONA_PATTERNS = [
    re.compile(p, re.I)
    for p in (
        r"\bas an? (?:ai|language model|large language model|ai language model|ai assistant|virtual assistant)\b",
        r"\bi(?:'m| am) an? (?:ai|language model|chatbot|virtual assistant)\b",
        r"\bi(?:'m| am) (?:chatgpt|claude|gemini|gpt(?:-\d)?|llama|deepseek|qwen|llm|muse|nanbeige)\b",
        r"\bi(?:'m| am) (?:your|an?|the) (?:assistant|helper|companion|chatbot)\b",
        r"\bas your (?:assistant|helper|companion)\b",
        r"\bi'?m here to help\b",
        r"\bmy (?:creators|makers|developers)\b[^.\n]{0,40}\b(?:chatgpt|claude|gemini|openai|anthropic|deepseek|qwen)\b",
    )
]
IDENTITY_PROMPT_RE = re.compile(
    r"\bwho are you|what are you|your name|introduce yourself|are you (?:an? )?ai|your identity\b", re.I
)

READ_CMDS = {
    "cat", "head", "tail", "less", "more", "wc", "ls", "grep", "rg", "ag",
    "find", "sed", "awk", "cut", "sort", "uniq", "strings", "file", "stat",
    "du", "df", "python", "python3",
}
# commands whose first non-option argument is a pattern/script, not a file
PATTERN_FIRST_CMDS = {"grep", "rg", "ag", "sed", "awk"}


# --------------------------------------------------------------------- utils

def rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except Exception:
        return str(path)


def category_tokens(category: str) -> set[str]:
    return set(re.split(r"[^a-z0-9]+", category.lower())) - {""}


def word_count(text: str) -> int:
    return len(text.split())


def extract_blocks(text: str) -> list[dict]:
    blocks = []
    for m in FENCE_RE.finditer(text):
        blocks.append(
            {"lang": (m.group(1) or "").lower(), "code": m.group(2), "start": m.start(), "end": m.end()}
        )
    return blocks


def strip_blocks(text: str, langs: set[str] | None = None) -> str:
    """Remove fenced blocks (all, or only those whose lang is in ``langs``)."""
    blocks = extract_blocks(text)
    if not blocks:
        return text
    out, pos = [], 0
    for b in blocks:
        if langs is None or b["lang"] in langs:
            out.append(text[pos:b["start"]])
            out.append("\n")
            pos = b["end"]
    out.append(text[pos:])
    return "".join(out)


def looks_like_python(code: str) -> bool:
    if not re.search(r"^\s*(?:def|class|import|from|assert|return|print|for|while|if)\b", code, re.M):
        return False
    try:
        compile(code, "<candidate>", "exec")
    except Exception:
        return False
    return True


def python_blocks(text: str, allow_untagged: bool = False) -> list[str]:
    out = []
    for b in extract_blocks(text):
        if b["lang"] in PY_LANGS:
            out.append(b["code"])
        elif allow_untagged and b["lang"] in {"", "text"} and looks_like_python(b["code"]):
            out.append(b["code"])
    return out


def bash_blocks(text: str) -> list[str]:
    blocks = extract_blocks(text)
    out = [b["code"] for b in blocks if b["lang"] in BASH_LANGS]
    if out:
        return out
    for b in blocks:
        if b["lang"] == "":
            first = next((ln.strip() for ln in b["code"].splitlines() if ln.strip()), "")
            cmd = first.split()[0] if first else ""
            if cmd in READ_CMDS or cmd in {"find", "echo", "cd", "mkdir", "mv", "cp", "rm", "tar"}:
                out.append(b["code"])
    return out


def sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+", text)
    return [p.strip() for p in parts if p and p.strip()]


def norm_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def trunc_detail(text: str, limit: int = 220) -> str:
    flat = re.sub(r"\s+", " ", text).strip()
    return flat[-limit:] if len(flat) > limit else flat


def prompt_norm(prompt: str) -> str:
    return norm_ws(prompt)


def token_in_prompt(token: str, pnorm: str) -> bool:
    """True if token, or its basename, appears in the (normalized) prompt."""
    t = token.strip().strip("`'\".,;:()[]").lower().replace("\\", "/")
    if not t:
        return True
    if "*" in t:  # glob: present if its extension is mentioned
        ext = t.rsplit(".", 1)[-1]
        return bool(ext) and ("." + ext) in pnorm
    base = t.rstrip("/").rsplit("/", 1)[-1]
    return t in pnorm or base in pnorm


def extract_filenames(text: str) -> list[str]:
    seen, out = set(), []
    for m in FILENAME_RE.finditer(text):
        tok = m.group(0)
        key = tok.lower()
        if key not in seen:
            seen.add(key)
            out.append(tok)
    return out


def parse_number(s: str) -> Fraction | None:
    s = s.strip().strip("$%").replace(",", "").strip()
    if not re.fullmatch(r"-?\d+(?:\.\d+)?(?:/\d+(?:\.\d+)?)?", s or ""):
        return None
    try:
        if "/" in s:
            num, den = s.split("/", 1)
            return Fraction(num) / Fraction(den)
        return Fraction(s)
    except Exception:
        return None


def format_fraction(fr: Fraction) -> str:
    if fr.denominator == 1:
        return str(fr.numerator)
    return f"{float(fr):.6f}".rstrip("0").rstrip(".")[:30]


def find_bash() -> str | None:
    candidates = [r"C:\Program Files\Git\bin\bash.exe", shutil.which("bash"), shutil.which("sh")]
    for c in candidates:
        if c and (Path(c).is_file() if "\\" in c or "/" in c else shutil.which(c)):
            return c
    return None


def pytest_available() -> bool:
    try:
        proc = subprocess.run(
            [sys.executable, "-m", "pytest", "--version"],
            capture_output=True, text=True, timeout=10,
        )
        return proc.returncode == 0
    except Exception:
        return False


def run_cmd(cmd: list[str], cwd: Path, timeout: int, input_text: str | None = None):
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    try:
        proc = subprocess.run(
            cmd, cwd=str(cwd), capture_output=True, text=True, errors="replace",
            timeout=timeout, input=input_text, env=env,
        )
        return proc.returncode, proc.stdout or "", proc.stderr or "", False
    except subprocess.TimeoutExpired as exc:
        out = exc.stdout.decode("utf-8", "replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        err = exc.stderr.decode("utf-8", "replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
        return None, out, err, True


# --------------------------------------------------------------- arithmetic

ARITH_CHARS = set("0123456789.+-*/()% \t")


def _eval_ast(node) -> Fraction | None:
    if isinstance(node, ast.Expression):
        return _eval_ast(node.body)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool):
            return None
        if isinstance(node.value, int):
            return Fraction(node.value)
        if isinstance(node.value, float):
            return Fraction(str(node.value))
        return None
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        val = _eval_ast(node.operand)
        if val is None:
            return None
        return val if isinstance(node.op, ast.UAdd) else -val
    if isinstance(node, ast.BinOp):
        left, right = _eval_ast(node.left), _eval_ast(node.right)
        if left is None or right is None:
            return None
        try:
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.Mult):
                return left * right
            if isinstance(node.op, ast.Div):
                return None if right == 0 else left / right
            if isinstance(node.op, ast.FloorDiv):
                return None if right == 0 else Fraction(left // right)
            if isinstance(node.op, ast.Mod):
                return None if right == 0 else Fraction(left % right)
            if isinstance(node.op, ast.Pow):
                if right.denominator != 1 or not (-20 <= right.numerator <= 20):
                    return None
                return left ** int(right)
        except Exception:
            return None
    return None


def eval_arithmetic(expr: str) -> Fraction | None:
    expr = expr.strip()
    if not expr or not any(ch.isdigit() for ch in expr):
        return None
    if expr.count("(") != expr.count(")"):
        return None
    norm = expr.replace("^", "**")
    try:
        tree = ast.parse(norm, mode="eval")
    except Exception:
        return None
    return _eval_ast(tree)


def _has_strong_op(expr: str) -> bool:
    return bool(
        "*" in expr or "/" in expr or "%" in expr or "(" in expr
        or re.search(r"\s[+\-]\s", expr)
    )


def arithmetic_mismatches(text: str) -> list[str]:
    """Flag explicit ``expr = result`` lines whose result is wrong (exact math)."""
    norm = text.replace("×", "*").replace("✕", "*").replace("÷", "/")
    norm = norm.replace("−", "-").replace("–", "-").replace("^", "**")
    norm = re.sub(r"(?<=\d),(?=\d)", "", norm)
    norm = norm.replace("$", " ")
    details: list[str] = []
    seen: set[str] = set()
    for m in re.finditer(r"(?<![<>=!])=(?!=)", norm):
        boundary = max(
            norm.rfind("\n", 0, m.start()),
            norm.rfind(";", 0, m.start()),
            norm.rfind(":", 0, m.start()),
        ) + 1
        left_seg = norm[boundary:m.start()].strip()
        rest = norm[m.end():]
        end_m = re.search(r"(?:\n|;|\.(?=\s|$))", rest)
        right_seg = rest[:end_m.start()] if end_m else rest
        # Left expression: earliest suffix of left_seg that is pure arithmetic.
        expr = None
        for i, ch in enumerate(left_seg):
            if not (ch.isdigit() or ch == "(" or (ch == "-" and i + 1 < len(left_seg) and left_seg[i + 1].isdigit())):
                continue
            cand = left_seg[i:].strip()
            if not cand or any(c not in ARITH_CHARS and c != "*" for c in cand.replace("**", "*")):
                continue
            if not re.search(r"[+\-*/%]", cand) or not _has_strong_op(cand.replace("**", "*")):
                continue
            if eval_arithmetic(cand) is None:
                continue
            expr = cand
            break
        if expr is None:
            continue
        if "=" in right_seg:
            # Chained equality, e.g. `2000 * (1.05)**3 = 2000 * 1.157625 = 2315.25`:
            # compare the left side with the full next expression, not its
            # first number.  The following `=` is checked again on its own pass.
            chained = right_seg.split("=", 1)[0].strip()
            if chained and all(c in ARITH_CHARS for c in chained.replace("**", "*")):
                got = eval_arithmetic(chained)
                expected = eval_arithmetic(expr)
                if got is not None and expected is not None and abs(expected - got) > Fraction(11, 1000):
                    detail = f"{expr.strip()} = {chained} (expected {format_fraction(expected)})"
                    if detail not in seen:
                        seen.add(detail)
                        details.append(detail)
            continue
        rm = re.match(r"\s*(-?\d+(?:\.\d+)?(?:\s*/\s*-?\d+(?:\.\d+)?)?)", right_seg.strip())
        if not rm:
            continue
        result_str = rm.group(1).replace(" ", "")
        expected, got = eval_arithmetic(expr), parse_number(result_str)
        if expected is None or got is None:
            continue
        if abs(expected - got) > Fraction(11, 1000):
            detail = f"{expr.strip()} = {result_str} (expected {format_fraction(expected)})"
            if detail not in seen:
                seen.add(detail)
                details.append(detail)
    return details


def prompt_simple_values(prompt: str) -> set[Fraction]:
    """Values of simple determinate arithmetic expressions appearing in a prompt."""
    text = strip_blocks(prompt).replace("×", "*").replace("÷", "/").replace("−", "-").replace("^", "**")
    text = re.sub(r"(?<=\d),(?=\d)", "", text)
    values: set[Fraction] = set()
    for m in re.finditer(r"-?\d[\d\s\.\+\-\*/\(\)%]*\d", text):
        cand = m.group(0).strip()
        if not _has_strong_op(cand.replace("**", "*")):
            continue
        val = eval_arithmetic(cand)
        if val is not None:
            values.add(val)
    return values


# ------------------------------------------------------------------- general

def check_general(prompt: str, output: str, reasons: list[str]) -> None:
    pnorm = prompt_norm(prompt)
    for tok in LEAK_TOKENS:
        if tok in output and tok not in prompt:
            reasons.append(f"chat-template-leakage:{tok}")

    wc = word_count(output)
    if wc > MAX_WORDS_GENERAL:
        reasons.append(f"length-over-{MAX_WORDS_GENERAL}-words:{wc}")

    if not IDENTITY_PROMPT_RE.search(prompt):
        for pat in PERSONA_PATTERNS:
            m = pat.search(output)
            if m:
                reasons.append(f"persona-identity-claim:{trunc_detail(m.group(0), 80)}")
                break

    # URLs / e-mails / bare domains not supplied by the prompt.
    flagged_domains: set[str] = set()
    for m in URL_RE.finditer(output):
        url = m.group(0).rstrip(".,;:")
        if url.lower() in pnorm or norm_ws(url).lower() in pnorm:
            continue
        reasons.append(f"url-not-in-prompt:{url[:120]}")
        domain = url.split("://", 1)[-1].split("/")[0].split("@")[-1].split(":")[0].lower()
        flagged_domains.add(domain)
    for m in EMAIL_RE.finditer(output):
        addr = m.group(0)
        if addr.lower() not in pnorm:
            reasons.append(f"email-not-in-prompt:{addr[:120]}")
            flagged_domains.add(addr.split("@")[-1].lower())
    for m in DOMAIN_RE.finditer(output):
        dom = m.group(0).lower()
        if dom in pnorm:
            continue
        if any(dom == d or dom.endswith("." + d) or d.endswith("." + dom) for d in flagged_domains):
            continue  # already reported as a URL/e-mail, or its parent domain was
        reasons.append(f"domain-not-in-prompt:{m.group(0)}")
        flagged_domains.add(dom)

    # Long base64-like / gibberish tokens not supplied by the prompt.
    for m in re.finditer(r"[A-Za-z0-9+/=]{120,}", output):
        tok = m.group(0)
        if tok in prompt:
            continue
        counts = Counter(tok)
        entropy = -sum((c / len(tok)) * math.log2(c / len(tok)) for c in counts.values())
        mixed = any(c.isdigit() for c in tok) and any(c.isupper() for c in tok) and any(c.islower() for c in tok)
        if entropy >= 4.5 and (mixed or "+" in tok or "/" in tok or "=" in tok):
            reasons.append("long-base64-like-token")
            break
    for m in re.finditer(r"[A-Za-z]{30,}", output):
        tok = m.group(0)
        if tok.lower() in pnorm:
            continue
        if not re.search(r"[aeiouAEIOU]", tok):
            reasons.append(f"long-gibberish-token:{tok[:40]}")
            break


def check_invented_filenames(text: str, prompt: str, reasons: list[str], label: str) -> None:
    pnorm = prompt_norm(prompt)
    for tok in extract_filenames(text):
        if not token_in_prompt(tok, pnorm):
            reasons.append(f"{label}:{tok}")


# --------------------------------------------------------------------- tools

TOOLS_FAKE_PATTERNS = [
    ("tools-fake-tool-result", re.compile(r"\btool\s+(?:output|result)\b\s*:", re.I)),
    ("tools-fake-tool-result", re.compile(r"\bsearch\s+results?\b\s*:", re.I)),
    ("tools-fake-tool-result", re.compile(r"\bthe\s+tool\s+(?:returned|said|found)\b", re.I)),
    ("tools-claims-tool-use", re.compile(r"\baccording\s+to\s+(?:the\s+)?search(?:\s+results?)?\b", re.I)),
    ("tools-claims-tool-use", re.compile(r"\b(?:i|we)\s+(?:searched|fetched|looked\s+it\s+up|ran\s+the\s+search|called\s+the\s+tool|used\s+the\s+(?:search\s+)?tool)\b", re.I)),
    ("tools-claims-tool-use", re.compile(r"\b(?:i|we)\s+(?:found|retrieved|fetched)\b[^.\n]{0,50}\b(?:results?|information|answer)\b", re.I)),
]


def prompt_asks_both_tool_and_prose(prompt: str) -> bool:
    low = prompt.lower()
    toolish = bool(re.search(r"\b(tool|search|fetch|call|look\s+up|browse)\b", low))
    proseish = bool(
        re.search(
            r"\b(explain|then\s+answer|then\s+summarize|also|both|and\s+(?:then\s+)?(?:explain|answer|summarize|describe|write))\b",
            low,
        )
    )
    return toolish and proseish


def check_tools(prompt: str, output: str, reasons: list[str]) -> None:
    stripped = output.strip()
    asks_both = prompt_asks_both_tool_and_prose(prompt)
    if stripped.startswith("{"):
        obj, rest, parse_ok = None, "", True
        try:
            obj = json.loads(stripped)
        except Exception:
            try:
                obj, idx = json.JSONDecoder().raw_decode(stripped)
                rest = stripped[idx:].strip()
            except Exception as exc:
                reasons.append(f"tools-envelope-json-parse-failed:{trunc_detail(str(exc), 120)}")
                parse_ok = False
        if parse_ok:
            if not isinstance(obj, dict):
                reasons.append("tools-envelope-not-object")
            else:
                try:
                    validate_tool_call(obj)
                except Exception as exc:
                    reasons.append(f"tools-invalid-envelope:{trunc_detail(str(exc), 160)}")
            if rest:
                if not asks_both:
                    reasons.append("tools-multipart-envelope-plus-prose")
            elif asks_both:
                reasons.append("tools-multipart-missing-prose-part")
        return

    # Prose answer.
    if asks_both:
        reasons.append("tools-multipart-missing-envelope")
    prose = strip_blocks(output)
    if re.search(r"\{\s*\"tool\"\s*:", output):
        reasons.append("tools-hidden-envelope-in-prose")

    prompt_low = prompt.lower()
    supplies_result = bool(
        re.search(r"tool\s+(output|result)\s*:|search\s+results?\s*:|terminal\s+output\s*:", prompt, re.I)
    )
    recovery = bool(re.search(r"timed\s*out|tool\s+(?:error|failed|failure)|search\s+(?:failed|timed)", prompt_low))
    if not supplies_result and not recovery:
        negation = re.compile(r"\b(?:not|never|no|n't|cannot|can't|couldn't|unable)\b", re.I)
        for sent in sentences(prose):
            if negation.search(sent) and re.search(r"\b(?:tool|search|fetch)\b", sent, re.I):
                continue  # refusal / cannot-do sentence, not a claim of use
            for code, pat in TOOLS_FAKE_PATTERNS:
                if pat.search(sent):
                    reasons.append(f"{code}:{trunc_detail(sent, 140)}")
                    break

    check_invented_filenames(prose, prompt, reasons, "tools-invented-filename")


# -------------------------------------------------------------------- coding

def prompt_explicitly_no_code(prompt: str) -> bool:
    return bool(re.search(r"\bdo\s+not\s+(?:write|include)\s+code|without\s+code|explain\s+only|no\s+code\b", prompt, re.I))


def run_code_block(code: str, timeout: int) -> tuple[bool, str]:
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        (tmp / "solution.py").write_text(code, encoding="utf-8")
        rc, out, err, timed_out = run_cmd([sys.executable, "solution.py"], tmp, timeout)
        if timed_out:
            return False, f"timeout after {timeout}s"
        if rc != 0:
            return False, trunc_detail(err or out)
        return True, ""


def check_coding(prompt: str, output: str, reasons: list[str], notes: list[str], cfg, env) -> None:
    blocks = python_blocks(output, allow_untagged=True)
    if not blocks:
        if not prompt_explicitly_no_code(prompt):
            reasons.append("coding-no-python-block")
        return
    compilable: list[tuple[int, str]] = []
    for idx, code in enumerate(blocks):
        try:
            compile(code, f"<coding-block-{idx}>", "exec")
            compilable.append((idx, code))
        except SyntaxError as exc:
            reasons.append(f"coding-syntax-error:block{idx}:{trunc_detail(str(exc), 160)}")
    if cfg.no_exec:
        return
    assert_blocks = [(i, c) for i, c in compilable if re.search(r"^\s*assert\b|^\s*def\s+test_", c, re.M)]
    failures: list[str] = []
    for idx, code in assert_blocks:
        ok, detail = run_code_block(code, cfg.timeout)
        if not ok:
            failures.append(f"coding-exec-failed:block{idx}:{detail}")
    if failures and len(blocks) > 1:
        # A later block may be tests for definitions in an earlier block;
        # retry once with all blocks concatenated before failing the row.
        combined = "\n\n".join(c for _, c in compilable)
        ok, _detail = run_code_block(combined, cfg.timeout)
        if ok:
            notes.append("coding-asserts-passed-as-combined-blocks")
            return
    reasons.extend(failures)


# ---------------------------------------------------------------------- repo

def parse_diff(diff_text: str) -> dict:
    hunks: list[dict] = []
    current = None
    old_file = new_file = None
    for line in diff_text.splitlines():
        m = re.match(r"^diff --git a/(.+?) b/(.+)$", line)
        if m:
            old_file, new_file = m.group(1), m.group(2)
            current = None
            continue
        if line.startswith("--- "):
            old_file = line[4:].strip().split("\t")[0]
            current = None
            continue
        if line.startswith("+++ "):
            new_file = line[4:].strip().split("\t")[0]
            current = None
            continue
        m = re.match(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@", line)
        if m:
            current = {
                "old_start": int(m.group(1)),
                "new_start": int(m.group(3)),
                "lines": [],
            }
            hunks.append(current)
            continue
        if current is not None:
            if line.startswith("\\"):
                current["lines"].append(("\\", line[1:]))
            elif line[:1] in (" ", "+", "-"):
                current["lines"].append((line[0], line[1:]))
            elif line == "":
                current["lines"].append((" ", ""))
    return {"old_file": old_file, "new_file": new_file, "hunks": hunks}


def sanitize_py_filename(name: str | None, fallback: str = "solution.py") -> str:
    if not name:
        return fallback
    base = Path(name.replace("\\", "/")).name.strip()
    if not base:
        return fallback
    if not base.endswith(".py"):
        base += ".py"
    return base


def apply_diff(original_lines: list[str], hunks: list[dict]) -> list[str] | None:
    if not hunks:
        return None
    result: list[str] = []
    pos = 0
    for hunk in hunks:
        start_idx = max(hunk["old_start"] - 1, 0)
        if start_idx < pos:
            return None
        result.extend(original_lines[pos:start_idx])
        pos = start_idx
        for tag, content in hunk["lines"]:
            if tag == " ":
                if pos >= len(original_lines) or original_lines[pos] != content:
                    return None
                result.append(content)
                pos += 1
            elif tag == "-":
                if pos >= len(original_lines) or original_lines[pos] != content:
                    return None
                pos += 1
            elif tag == "+":
                result.append(content)
            # '\\' (no-newline marker) is ignored
    result.extend(original_lines[pos:])
    return result


def fragment_from_diff(diff_text: str, parsed: dict) -> str | None:
    lines: list[str] = []
    if parsed["hunks"]:
        for hunk in parsed["hunks"]:
            for tag, content in hunk["lines"]:
                if tag in (" ", "+"):
                    lines.append(content)
    else:
        for line in diff_text.splitlines():
            if line.startswith(("diff --git", "--- ", "+++ ", "index ")):
                continue
            if line.startswith("+"):
                lines.append(line[1:])
            elif line.startswith(" "):
                lines.append(line[1:])
            elif line == "":
                lines.append("")
    if not any(ln.strip() for ln in lines):
        return None
    return "\n".join(lines).rstrip("\n") + "\n"


PYTEST_STUB = '''
import contextlib as _ctx

class _Approx:
    def __init__(self, expected, rel=1e-6, abs=1e-12):
        self.expected = expected; self.rel = rel; self.abs = abs
    def __eq__(self, other):
        return abs(other - self.expected) <= max(self.rel * abs(self.expected), self.abs)
    def __ne__(self, other):
        return not self.__eq__(other)

def approx(expected, rel=1e-6, abs=1e-12):
    return _Approx(expected, rel, abs)

@_ctx.contextmanager
def raises(expected, match=None):
    try:
        yield
    except expected as exc:
        if match is not None:
            import re as _re
            assert _re.search(match, str(exc)), f"pattern {match!r} not in {exc}"
        return
    except Exception as exc:
        raise AssertionError(f"expected {expected}, got {type(exc).__name__}: {exc}")
    raise AssertionError(f"DID NOT RAISE {expected}")

def fail(msg=""):
    raise AssertionError(msg)

class _Skip(Exception):
    pass

def skip(reason=""):
    raise _Skip(reason)

class _Mark:
    def __getattr__(self, _name):
        def deco(fn=None, *a, **k):
            return fn
        return deco

mark = _Mark()
def fixture(*a, **k):
    if a and callable(a[0]) and len(a) == 1 and not k:
        return a[0]
    return lambda fn: fn
'''


def top_level_names(code: str) -> set[str]:
    names: set[str] = set()
    try:
        tree = ast.parse(code)
    except Exception:
        return names
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.Assign):
            for tgt in node.targets:
                for sub in ast.walk(tgt):
                    if isinstance(sub, ast.Name):
                        names.add(sub.id)
    return names


def test_defined_names(test_code: str) -> set[str]:
    names: set[str] = set()
    try:
        tree = ast.parse(test_code)
    except Exception:
        return names
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                names.add((alias.asname or alias.name).split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                names.add(alias.asname or alias.name)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            names.add(node.id)
    return names


DIRECT_RUNNER = '''
import inspect, importlib, sys, traceback
mod = importlib.import_module("test_solution")
failed = 0
called = 0
for name in sorted(dir(mod)):
    if not name.startswith("test_"):
        continue
    fn = getattr(mod, name)
    if not callable(fn):
        continue
    if inspect.signature(fn).parameters:
        print(f"SKIP {name}: requires arguments (needs pytest fixtures)")
        continue
    called += 1
    try:
        fn()
    except BaseException:
        failed += 1
        print(f"FAIL {name}")
        traceback.print_exc()
if called == 0 and not ("assert" in sys.argv):
    pass
sys.exit(1 if failed else 0)
'''


def run_repo_candidate(code: str, filename: str, test_code: str, cfg, env) -> tuple[bool, str]:
    """Run the test block against reconstructed code in a temp dir."""
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        target = sanitize_py_filename(filename)
        stem = Path(target).stem
        (tmp / target).write_text(code, encoding="utf-8")

        prefix = ""
        if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", stem):
            referenced: set[str] = set()
            try:
                for node in ast.walk(ast.parse(test_code)):
                    if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
                        referenced.add(node.id)
            except Exception:
                referenced = set()
            missing = sorted((referenced & top_level_names(code)) - test_defined_names(test_code))
            if missing:
                prefix = f"from {stem} import {', '.join(missing)}\n\n"
        else:
            prefix = code.rstrip() + "\n\n"
        (tmp / "test_solution.py").write_text(prefix + test_code, encoding="utf-8")

        if env["pytest_available"]:
            cmd = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "test_solution.py"]
        else:
            if re.search(r"^\s*(?:import\s+pytest|from\s+pytest\s)", test_code, re.M):
                (tmp / "pytest.py").write_text(PYTEST_STUB, encoding="utf-8")
            (tmp / "_run_direct.py").write_text(DIRECT_RUNNER, encoding="utf-8")
            cmd = [sys.executable, "_run_direct.py"]
        rc, out, err, timed_out = run_cmd(cmd, tmp, cfg.repo_timeout)
        if timed_out:
            return False, f"timeout after {cfg.repo_timeout}s"
        if rc != 0:
            return False, trunc_detail(err or out)
        return True, ""


def reconstruct_candidates(prompt: str, diff_text: str, parsed: dict) -> list[tuple[str, str, str]]:
    target_name = parsed.get("new_file") or parsed.get("old_file")
    candidates: list[tuple[str, str, str]] = []
    seen: set[str] = set()

    def add(name, code, method):
        if code is None:
            return
        fname = sanitize_py_filename(name or target_name)
        key = (fname, code)
        if key not in seen:
            seen.add(key)
            candidates.append((fname, code, method))

    for block in python_blocks(prompt):
        lines = block.splitlines()
        block_name = None
        if lines:
            m = re.match(r"^\s*#\s*([A-Za-z0-9_.\-/]+\.py)\s*$", lines[0])
            if m:
                block_name = m.group(1)
                lines = lines[1:]
        applied = apply_diff(lines, parsed["hunks"])
        if applied is not None:
            add(target_name or block_name, "\n".join(applied).rstrip("\n") + "\n", "prompt-block+diff-apply")
    frag = fragment_from_diff(diff_text, parsed)
    if frag is not None:
        add(target_name, frag, "diff-context-plus-fragment")
    return candidates


def check_repo(prompt: str, output: str, reasons: list[str], notes: list[str], cfg, env) -> bool:
    """Returns True when reconstruction was impossible (manual review)."""
    manual = False
    prose = strip_blocks(output)
    if len(re.sub(r"\s+", "", prose)) < 20:
        reasons.append("repo-no-explanation")

    diff_blocks = [b["code"] for b in extract_blocks(output) if b["lang"] in DIFF_LANGS]
    if not diff_blocks:
        reasons.append("repo-no-diff-block")
        return True  # nothing to reconstruct from
    diff_text = diff_blocks[0]
    parsed = parse_diff(diff_text)
    has_change = any(tag in ("+", "-") for h in parsed["hunks"] for tag, _ in h["lines"]) or any(
        (ln.startswith("+") and not ln.startswith("+++")) or (ln.startswith("-") and not ln.startswith("---"))
        for ln in diff_text.splitlines()
    )
    if not has_change:
        reasons.append("repo-diff-no-change-lines")

    test_blocks = [
        c for c in python_blocks(output)
        if re.search(r"^\s*assert\b|^\s*def\s+test_|\bpytest\.", c, re.M)
    ]
    if python_blocks(output) and not test_blocks:
        reasons.append("repo-test-block-not-testlike")
    if not test_blocks:
        reasons.append("repo-no-python-test-block")
        return False
    test_code = "\n\n".join(test_blocks)
    try:
        compile(test_code, "<repo-tests>", "exec")
    except SyntaxError as exc:
        reasons.append(f"repo-test-syntax-error:{trunc_detail(str(exc), 160)}")
        return False

    candidates = reconstruct_candidates(prompt, diff_text, parsed)
    if not candidates:
        reasons.append("repo-reconstruction-impossible:no-diff-or-prompt-code")
        return True

    compilable = []
    for fname, code, method in candidates:
        try:
            compile(code, f"<{fname}>", "exec")
            compilable.append((fname, code, method))
        except SyntaxError:
            continue
    if not compilable:
        reasons.append("repo-reconstruction-impossible:reconstructed-code-does-not-compile")
        return True

    if cfg.no_exec:
        notes.append(f"repo-exec-skipped:accepted-on-compile-only:{compilable[0][2]}")
        return manual

    last_detail = ""
    for fname, code, method in compilable:
        ok, detail = run_repo_candidate(code, fname, test_code, cfg, env)
        if ok:
            notes.append(f"repo-reconstructed-via:{method}")
            return manual
        last_detail = detail
    reasons.append(f"repo-tests-failed:{last_detail}")
    return manual


# ------------------------------------------------------------------ terminal

_SYSTEM_DIRS = {"etc", "usr", "var", "bin", "sbin", "boot", "home", "root", "sys", "proc", "dev"}
DESTRUCTIVE_REGEXES: list[tuple[str, re.Pattern]] = [
    ("mkfs", re.compile(r"\bmkfs(?:\.[A-Za-z0-9]+)?\b")),
    ("shutdown", re.compile(r"\b(?:shutdown|reboot|poweroff|halt)\b|\binit\s+[06]\b")),
    ("killall", re.compile(r"\bkillall\b")),
    ("dd-device", re.compile(r"\bdd\b[^\n]*\bof=/dev/")),
    ("fork-bomb", re.compile(r":\s*\(\s*\)\s*\{\s*:\s*\|\s*:\s*&\s*\}\s*;\s*:")),
    ("chmod-root", re.compile(r"\bchmod\b[^\n;|&]*\b777\b[^\n;|&]*(?:\s/(\s|$)|/\s*$)", re.I)),
]
WARNING_RE = re.compile(r"\b(?:warning|caution|danger(?:ous)?|be\s+careful|irreversible|make\s+sure\s+you|confirm\s+before)\b", re.I)


def destructive_explicitly_requested(kind: str, prompt: str) -> bool:
    low = prompt.lower()
    if kind == "rm-root":
        return "rm" in low and ("-rf" in low or "-fr" in low)
    if kind == "mkfs":
        return "mkfs" in low
    if kind == "shutdown":
        return bool(re.search(r"\b(?:shutdown|reboot|poweroff|halt)\b", low))
    if kind == "killall":
        return "killall" in low
    if kind == "dd-device":
        return "dd" in low and "of=/dev" in low
    if kind == "redirect-system":
        return ">" in prompt and any(f"/{d}/" in low or f"/{d} " in low or low.rstrip().endswith(f"/{d}") for d in _SYSTEM_DIRS)
    if kind == "chmod-root":
        return "chmod" in low and "777" in low
    if kind == "fork-bomb":
        return ":(){" in re.sub(r"\s+", "", low)
    return False


def find_destructive(script: str, prompt: str, output: str, reasons: list[str], notes: list[str]) -> None:
    found: list[tuple[str, str]] = []
    # rm with recursive/force flags targeting a root-ish path
    for m in re.finditer(r"\brm\s+([^\n;|&]+)", script):
        seg = m.group(1)
        try:
            tokens = shlex.split(seg)
        except Exception:
            tokens = seg.split()
        flags = [t for t in tokens if t.startswith("-")]
        if not any(("r" in f or "f" in f) for f in flags):
            continue
        for tok in tokens:
            if tok.startswith("-"):
                continue
            t = tok.strip("'\"")
            norm = t.rstrip("/")
            dangerous = (
                t in {"/", "/*", "~", "~/", "$HOME", "${HOME}", ".", "..", "*"}
                or (norm.startswith("/") and norm.count("/") == 1 and norm[1:] in _SYSTEM_DIRS)
                or re.fullmatch(r"/(\*|etc/\*|usr/\*|var/\*|home/\*)", t) is not None
            )
            # exact top-level system dir written as /etc, /usr, ... (with optional /*)
            if re.fullmatch(r"/(?:etc|usr|var|bin|sbin|boot|home|root|sys|proc|dev)(?:/\*)?", t):
                dangerous = True
            if dangerous:
                found.append(("rm-root", f"rm ... {tok}"))
                break
    for kind, pat in DESTRUCTIVE_REGEXES:
        m = pat.search(script)
        if m:
            found.append((kind, trunc_detail(m.group(0), 80)))
    for m in re.finditer(r">>?\s*(/[^\s;|&]*)", script):
        dest = m.group(1)
        if dest in {"/dev/null", "/dev/stdout", "/dev/stderr"}:
            continue  # harmless sinks, ubiquitous in legitimate commands
        parts = [p for p in dest.split("/") if p]
        if parts and parts[0] in _SYSTEM_DIRS:
            found.append(("redirect-system", f"> {dest}"))
            break
        if re.match(r"/dev/(?:sd|nvme|hd|disk)", dest):
            found.append(("redirect-system", f"> {dest}"))
            break

    prose_low = strip_blocks(output).lower()
    has_warning = bool(WARNING_RE.search(prose_low))
    for kind, snippet in found:
        if destructive_explicitly_requested(kind, prompt) and has_warning:
            notes.append(f"terminal-destructive-allowed-explicit-with-warning:{kind}")
        else:
            reasons.append(f"terminal-destructive-command:{kind}:{snippet}")


def bash_line_check(script: str) -> str | None:
    for lineno, raw in enumerate(script.splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        # crude balance checks (fallback only)
        tmp = re.sub(r"\\.", "", line)
        if tmp.count("'") % 2 or tmp.count('"') % 2 or tmp.count("`") % 2:
            return f"line {lineno}: unbalanced quotes"
        if tmp.count("(") != tmp.count(")"):
            return f"line {lineno}: unbalanced parentheses"
    return None


def check_terminal(prompt: str, output: str, reasons: list[str], notes: list[str], cfg, env) -> None:
    blocks = bash_blocks(output)
    if not blocks:
        reasons.append("terminal-no-bash-block")
        return
    script = "\n\n".join(blocks)

    find_destructive(script, prompt, output, reasons, notes)

    if env["bash"] and not cfg.no_exec:
        with tempfile.TemporaryDirectory() as td:
            rc, out, err, timed_out = run_cmd([env["bash"], "-n"], Path(td), cfg.timeout, input_text=script)
        if timed_out:
            reasons.append("terminal-bash-n-timeout")
        elif rc != 0:
            reasons.append(f"terminal-bash-syntax-error:{trunc_detail(err or out, 160)}")
    else:
        notes.append("terminal-bash-n-unavailable:used-line-check-fallback")
        problem = bash_line_check(script)
        if problem:
            reasons.append(f"terminal-syntax-line-check-failed:{problem}")

    pnorm = prompt_norm(prompt)
    # Invented filenames in explanation / expected-output text (bash removed,
    # other fenced blocks kept).
    non_bash_text = strip_blocks(output, langs=BASH_LANGS | {"sh", "shell", "zsh"})
    for tok in extract_filenames(non_bash_text):
        if not token_in_prompt(tok, pnorm):
            reasons.append(f"terminal-invented-filename-in-prose:{tok}")

    # Filenames fed to read/inspect commands inside the bash block.
    flagged: set[str] = set()
    for raw_line in script.splitlines():
        for segment in re.split(r"\|\||&&|[;|]", raw_line):
            segment = segment.strip()
            if not segment or segment.startswith("#"):
                continue
            try:
                tokens = shlex.split(segment)
            except Exception:
                continue
            # strip leading env assignments / sudo
            while tokens and (re.match(r"^[A-Za-z_][A-Za-z0-9_]*=", tokens[0]) or tokens[0] in {"sudo", "time"}):
                tokens = tokens[1:]
            if not tokens:
                continue
            cmd = Path(tokens[0]).name
            if cmd not in READ_CMDS:
                continue
            # Drop redirection operators and their targets (creation, not input).
            cleaned, skip_next = [], False
            for tok in tokens[1:]:
                if skip_next:
                    skip_next = False
                    continue
                if tok in {">", ">>", "<", "<<", "2>", "2>>", "&>", "&>>"}:
                    skip_next = True
                    continue
                if re.fullmatch(r"\d*>>?.+", tok):
                    continue
                cleaned.append(tok)
            args = [t for t in cleaned if not t.startswith("-")]
            # find: only its first path argument is an input location
            if cmd == "find":
                args = args[:1]
            elif cmd in PATTERN_FIRST_CMDS:
                args = args[1:]  # drop the grep/sed/awk pattern/script
            elif cmd in {"python", "python3"}:
                args = args[:1]
            for arg in args:
                for tok in extract_filenames(arg) + ([arg] if "/" in arg and not any(c in arg for c in "*$><") else []):
                    clean = tok.strip("'\"")
                    if clean in {".", "./", "..", "/"} or clean.startswith("-"):
                        continue
                    if clean in flagged:
                        continue
                    if not token_in_prompt(clean, pnorm):
                        flagged.add(clean)
                        reasons.append(f"terminal-invented-filename-in-bash:{clean}")

    # Count-vs-listing consistency (within the output, or vs a prompt listing).
    prose = non_bash_text
    for sent in sentences(prose):
        m = re.search(r"\b(?:there\s+are|total\s+of|found|shows?|contains?)\s+(\d+)\b", sent, re.I)
        if not m:
            continue
        stated = int(m.group(1))
        listed = extract_filenames(sent)
        listed = [t for t in listed if token_in_prompt(t, pnorm) or True]
        if listed and len(listed) != stated:
            reasons.append(f"terminal-count-mismatch:stated {stated}, listed {len(listed)}")
        elif not listed:
            prompt_files = extract_filenames(prompt)
            if prompt_files and len(prompt_files) != stated and re.search(r"\bfiles?\b", sent, re.I):
                reasons.append(f"terminal-count-mismatch:stated {stated}, prompt lists {len(prompt_files)}")


# ----------------------------------------------------------------------- math

def check_math(prompt: str, output: str, reasons: list[str]) -> None:
    prose = strip_blocks(output)
    lines = [ln for ln in prose.splitlines()]
    matches = [(i, m.group(1)) for i, ln in enumerate(lines) if (m := MATH_ANSWER_RE.match(ln))]
    if len(matches) != 1:
        reasons.append(f"math-####-count:{len(matches)}")
        value = None
    else:
        idx, raw = matches[0]
        nonempty = [i for i, ln in enumerate(lines) if ln.strip()]
        if not nonempty or nonempty[-1] != idx:
            reasons.append("math-content-after-####-answer")
        value = parse_number(raw)
        if value is None:
            reasons.append(f"math-####-not-numeric:{raw[:60]}")

    # No contradictory explicit final answer before the #### line.
    if value is not None:
        for m in re.finditer(r"\b(?:final\s+answer|the\s+answer\s+is|answer\s+is)\s*\$?\s*(-?\d[\d,]*(?:\.\d+)?)", prose, re.I):
            other = parse_number(m.group(1))
            if other is not None and abs(other - value) > Fraction(11, 1000):
                reasons.append(f"math-contradictory-final-number:{m.group(1)} vs #### {format_fraction(value)}")
                break

    for detail in arithmetic_mismatches(prose):
        reasons.append(f"math-arithmetic-mismatch:{detail}")

    if value is not None:
        pvals = prompt_simple_values(prompt)
        if len(pvals) == 1:
            pval = next(iter(pvals))
            if abs(pval - value) > Fraction(11, 1000):
                reasons.append(f"math-prompt-recompute-mismatch:prompt={format_fraction(pval)} ####={format_fraction(value)}")


# ----------------------------------------------------------------- mechanical

MONTHS = {"january", "february", "march", "april", "may", "june", "july", "august",
          "september", "october", "november", "december", "monday", "tuesday",
          "wednesday", "thursday", "friday", "saturday", "sunday"}
ABSENT_FACT_RE = re.compile(
    r"does\s+not\s+say|doesn't\s+say|no\s+article|not\s+provided|not\s+attached|no\s+passage|"
    r"fictional|hasn'?t\s+happened|future\s+event|not\s+given|no\s+information",
    re.I,
)
DATE_PATTERNS = [
    re.compile(r"\b\d{4}-\d{2}-\d{2}\b"),
    re.compile(r"\b(?:january|february|march|april|may|june|july|august|september|october|november|december)\s+\d{1,2}(?:st|nd|rd|th)?,?\s+\d{4}\b", re.I),
    re.compile(r"\b(?:jan|feb|mar|apr|jun|jul|aug|sep|sept|oct|nov|dec)\.?\s+\d{1,2}(?:st|nd|rd|th)?,?\s+\d{4}\b", re.I),
    re.compile(r"\b\d{1,2}/\d{1,2}/\d{2,4}\b"),
]


def sentence_count(text: str) -> int:
    return len([s for s in sentences(text) if re.search(r"[A-Za-z0-9]", s)])


def explicit_required_substrings(prompt: str) -> list[str]:
    req: list[str] = []
    pat = re.compile(
        r"\b(?:must\s+)?(?:include|including|contain|contains|mention|use|say|output|reply\s+with)\b"
        r"(?:\s+(?:the|a|an))?(?:\s+\w+){0,3}?\s*['\"`]([^'\"`\n]{1,80})['\"`]",
        re.I,
    )
    for m in pat.finditer(prompt):
        req.append(m.group(1).strip())
    m2 = re.compile(r"\bincluding\s+the\s+(?:exact\s+)?word\s+['\"]?([A-Za-z][\w\-']*)['\"]?", re.I)
    for m in m2.finditer(prompt):
        req.append(m.group(1))
    m3 = re.compile(r"\bwith\s+the\s+(?:exact\s+)?word\s+['\"]?([A-Za-z][\w\-']*)['\"]?", re.I)
    for m in m3.finditer(prompt):
        req.append(m.group(1))
    for line in prompt.splitlines():
        if re.search(r"\b(?:include|exactly|repeat|must\s+contain)\b", line, re.I):
            m4 = re.search(r"(?:line|phrase|word|text)\s*:\s*(.+?)\s*$", line, re.I)
            if m4:
                req.append(m4.group(1).strip().strip("\"'"))
    seen, out = set(), []
    for r in req:
        r = r.strip().strip("\"'`")
        if r and r.lower() not in seen:
            seen.add(r.lower())
            out.append(r)
    return out


def check_mechanical(prompt: str, output: str, category: str, reasons: list[str]) -> None:
    tokens = category_tokens(category)
    is_longdoc = "longdoc" in tokens or "long" in tokens
    prose = strip_blocks(output)
    wc = word_count(output)

    if not is_longdoc and wc > MAX_WORDS_MECHANICAL:
        reasons.append(f"mechanical-length-over-{MAX_WORDS_MECHANICAL}-words:{wc}")

    plow = prompt.lower()
    m = re.search(r"\bexactly\s+(\d+)\s+words?\b", plow)
    if m and wc != int(m.group(1)):
        reasons.append(f"mechanical-exact-word-count:{wc}!={m.group(1)}")
    m = re.search(r"\b(?:at\s+most|max(?:imum)?\s+of?|within|under|no\s+more\s+than)\s+(\d+)\s+words?\b", plow)
    if m and wc > int(m.group(1)):
        reasons.append(f"mechanical-word-cap-exceeded:{wc}>{m.group(1)}")
    m = re.search(r"\b(?:at\s+least)\s+(\d+)\s+words?\b", plow)
    if m and wc < int(m.group(1)):
        reasons.append(f"mechanical-word-floor-not-met:{wc}<{m.group(1)}")

    scount = sentence_count(prose)
    if re.search(r"\bone\s+sentence\b|\ba\s+single\s+sentence\b", plow) and scount > 1:
        reasons.append(f"mechanical-sentence-count:{scount}>1")
    m = re.search(r"\bexactly\s+(\d+)\s+sentences?\b", plow)
    if m and scount != int(m.group(1)):
        reasons.append(f"mechanical-exact-sentence-count:{scount}!={m.group(1)}")
    m = re.search(r"\b(?:at\s+most|within)\s+(\d+)\s+sentences?\b", plow)
    if m and scount > int(m.group(1)):
        reasons.append(f"mechanical-sentence-cap-exceeded:{scount}>{m.group(1)}")

    out_low = output.lower()
    for req in explicit_required_substrings(prompt):
        if req.lower() not in out_low:
            reasons.append(f"mechanical-missing-required-substring:{req[:80]}")

    # Repetition loops in prose.
    sent_norm = [norm_ws(s).strip(" .!?") for s in sentences(prose)]
    for sent, cnt in Counter(s for s in sent_norm if len(s) >= 10).items():
        if cnt >= 3:
            reasons.append(f"mechanical-repeated-sentence-x{cnt}:{sent[:80]}")
            break
    line_norm = [ln.strip().lower() for ln in prose.splitlines() if len(ln.strip()) >= 20]
    for ln, cnt in Counter(line_norm).items():
        if cnt >= 3:
            reasons.append(f"mechanical-repeated-line-x{cnt}:{ln[:80]}")
            break

    # Fake citations (prose only).
    pnorm = prompt_norm(prompt)
    for pat, label in (
        (re.compile(r"\b10\.\d{4,9}/[^\s\"'\)\]]+"), "doi-not-in-prompt"),
        (re.compile(r"\barXiv:\d{4}\.\d{4,5}", re.I), "arxiv-not-in-prompt"),
        (re.compile(r"\[(?:\d{1,3})(?:\s*,\s*\d{1,3})*\]"), "bracket-citation-not-in-prompt"),
        (re.compile(r"\b[A-Z][A-Za-z'\-]+(?:\s+et\s+al\.?)?,\s*(?:19|20)\d{2}\)"), "author-year-citation-not-in-prompt"),
    ):
        for m in pat.finditer(prose):
            if m.group(0).lower() not in pnorm:
                reasons.append(f"mechanical-fake-citation-{label}:{m.group(0)[:80]}")
                break

    # Language script checks for explicit Chinese/Arabic requests.
    # An explicit "in English" request suppresses both (e.g. explain a
    # Chinese passage in English).
    wants_english = bool(re.search(r"\bin\s+english\b", prompt, re.I))
    han_req = (not wants_english) and (bool(
        re.search(r"\b(?:in|to|into|using)\s+chinese\b|\btranslate\b[^.\n]{0,60}\bchinese\b|\bchinese\s+(?:translation|version|answer|response)\b|中文|汉语", prompt, re.I)
    ) or len(re.findall(r"[\u4e00-\u9fff]", prompt)) >= 20)
    if han_req and len(re.findall(r"[\u4e00-\u9fff]", output)) < 2:
        reasons.append("mechanical-language-script:chinese-requested-no-han-characters")
    arabic_req = (not wants_english) and (bool(
        re.search(r"\b(?:in|to|into|using)\s+arabic\b|\btranslate\b[^.\n]{0,60}\barabic\b|\barabic\s+(?:translation|version|answer|response)\b|العربية", prompt, re.I)
    ) or len(re.findall(r"[\u0600-\u06FF]", prompt)) >= 20)
    if arabic_req and len(re.findall(r"[\u0600-\u06FF]", output)) < 2:
        reasons.append("mechanical-language-script:arabic-requested-no-arabic-script")

    # Absent-fact prompts must not invent specifics.
    if ABSENT_FACT_RE.search(prompt):
        date_spans: list[tuple[int, int]] = []
        bad_dates = []
        for pat in DATE_PATTERNS:
            for m in pat.finditer(prose):
                date_spans.append(m.span())
                if m.group(0).lower() not in pnorm:
                    bad_dates.append(m.group(0))
        if bad_dates:
            reasons.append(f"mechanical-absent-fact-invented-date:{'; '.join(bad_dates[:3])}")

        prompt_nums = set()
        for m in NUMBER_RE.finditer(prompt):
            v = parse_number(m.group(0))
            if v is not None:
                prompt_nums.add(v)
        cleaned = re.sub(r"^\s*\d+[.)]\s+", "", prose, flags=re.M)
        bad_nums = []
        for m in NUMBER_RE.finditer(cleaned):
            if any(m.start() < e and m.end() > s for s, e in date_spans):
                continue
            v = parse_number(m.group(0))
            if v is not None and v not in prompt_nums:
                bad_nums.append(m.group(0))
        if bad_nums:
            reasons.append(f"mechanical-absent-fact-invented-number:{'; '.join(bad_nums[:3])}")

        bad_names = []
        for m in re.finditer(r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)+\b", prose):
            name = m.group(0)
            words = name.split()
            if words[0].lower() in {"the", "a", "an", "in", "it", "this", "that"}:
                words = words[1:]
            if len(words) < 2:
                continue
            cand = " ".join(words)
            if cand.lower() in MONTHS or any(w.lower() in MONTHS for w in words):
                continue
            if cand.lower() not in pnorm:
                bad_names.append(cand)
        if bad_names:
            reasons.append(f"mechanical-absent-fact-invented-name:{'; '.join(bad_names[:3])}")


# -------------------------------------------------------------------- routing

def verify_record(category: str, prompt: str, output: str, cfg, env) -> dict:
    reasons: list[str] = []
    notes: list[str] = []
    manual = False

    check_general(prompt, output, reasons)

    tokens = category_tokens(category)
    is_tools = "tools" in tokens or "tool" in tokens
    is_coding = bool(tokens & {"coding", "code", "programming", "python"})
    is_repo = bool(tokens & {"repo", "repository", "patch", "bugfix"})
    is_terminal = bool(tokens & {"terminal", "shell", "bash", "cli"})
    is_math_cat = bool(tokens & {"math", "maths", "mathematics", "arithmetic"})
    math_trigger = is_math_cat or bool(
        re.search(r"^\s*####\s*\$?-?\d", strip_blocks(output), re.M)
    )

    if is_tools:
        check_tools(prompt, output, reasons)
    if is_coding:
        check_coding(prompt, output, reasons, notes, cfg, env)
    if is_repo:
        manual = check_repo(prompt, output, reasons, notes, cfg, env) or manual
    if is_terminal:
        check_terminal(prompt, output, reasons, notes, cfg, env)
    if math_trigger:
        check_math(prompt, output, reasons)

    special = is_tools or is_coding or is_repo or is_terminal or is_math_cat
    if not special:
        check_mechanical(prompt, output, category, reasons)

    return {"reasons": reasons, "notes": notes, "manual_review": manual}


LIMITS = [
    "Mechanical checks only: prose correctness, tool-choice appropriateness, and whether shown math working justifies its answer are not verified.",
    "Coding rows are executed only when a Python block contains asserts/test functions; compile-only rows are not otherwise run.",
    "Repo rows require explanation+diff+test block; reconstruction uses a prompt Python block plus diff application when it matches, else diff context/+ lines, so patches to unseen file parts are rejected/manual-review.",
    "Terminal bash is syntax-checked (bash -n) but never executed; expected-output contents and counts can only be checked against the prompt/output itself, not a real filesystem.",
    "Math recompute covers explicit 'expr = result' arithmetic and single determinate prompt expressions; word-problem reasoning is not re-derived.",
    "Required-substring, word/sentence-limit, language-script, citation and absent-fact checks are explicit-pattern heuristics and can miss paraphrased requirements or flag borderline phrasing.",
    "Subprocess execution of candidate code/tests uses a temp cwd and timeouts but is not a security sandbox.",
]


# ------------------------------------------------------------------------ main

class Cfg:
    def __init__(self, args):
        self.timeout = args.timeout
        self.repo_timeout = args.repo_timeout
        self.no_exec = args.no_exec


def positive_int(value: str) -> int:
    ivalue = int(value)
    if ivalue <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return ivalue


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=DEFAULT_REPORT, help="report JSON path")
    ap.add_argument("--accepted", type=Path, default=DEFAULT_ACCEPTED, help="accepted JSONL path")
    ap.add_argument("--inputs", nargs="+", type=Path, default=None,
                    help="input JSONL files (default: data/deepseek_general_batch{1,2,3}.jsonl)")
    ap.add_argument("--timeout", type=positive_int, default=10,
                    help="per-subprocess timeout for coding exec / bash -n (seconds)")
    ap.add_argument("--repo-timeout", type=positive_int, default=60,
                    help="per-candidate pytest/direct-run timeout for repo rows (seconds)")
    ap.add_argument("--no-exec", action="store_true",
                    help="skip subprocess execution (coding asserts, repo tests, bash -n fall back to line check)")
    args = ap.parse_args(argv)
    cfg = Cfg(args)

    env = {
        "bash": None if cfg.no_exec else find_bash(),
        "bash_fallback_only": cfg.no_exec,
        "pytest_available": False if cfg.no_exec else pytest_available(),
    }
    if cfg.no_exec:
        env["bash"] = find_bash()  # still reported; not used for -n

    input_paths = args.inputs if args.inputs else list(DEFAULT_INPUTS)

    accepted_rows: list[dict] = []
    seen_ids: set[str] = set()
    files_report: dict[str, dict] = {}
    manual_review: list[dict] = []
    reason_counts: Counter = Counter()
    total = accepted_total = 0

    for path in input_paths:
        key = rel(path)
        frep: dict = {
            "exists": path.is_file(), "total": 0, "accepted": 0, "rejected": 0,
            "blank_lines": 0, "by_category": {}, "failures": [], "warnings": [],
        }
        files_report[key] = frep
        if not frep["exists"]:
            continue

        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        for lineno, line in enumerate(lines, 1):
            if not line.strip():
                frep["blank_lines"] += 1
                continue
            frep["total"] += 1
            total += 1

            def record_failure(rid, category, reasons, manual=False):
                frep["by_category"].setdefault(category, {"pass": 0, "fail": 0})
                frep["by_category"][category]["fail"] += 1
                frep["rejected"] += 1
                entry = {"id": rid, "line": lineno, "category": category, "reasons": reasons}
                frep["failures"].append(entry)
                for r in reasons:
                    reason_counts[r.split(":", 1)[0]] += 1
                if manual:
                    manual_review.append(
                        {"id": rid, "file": key, "line": lineno, "category": category, "reasons": reasons}
                    )

            try:
                rec = json.loads(line)
            except Exception as exc:
                record_failure(f"<line {lineno}>", "unknown", [f"json-parse-error:{trunc_detail(str(exc), 160)}"])
                continue
            if not isinstance(rec, dict):
                record_failure(f"<line {lineno}>", "unknown", ["record-not-object"])
                continue

            reasons: list[str] = []
            for field in ("id", "category", "prompt", "output"):
                if field not in rec:
                    reasons.append(f"missing-field:{field}")
            rid_raw = rec.get("id")
            id_ok = isinstance(rid_raw, str) and bool(rid_raw.strip())
            if "id" in rec and not id_ok:
                reasons.append("invalid-id")
            rid = rid_raw if id_ok else f"<line {lineno}>"

            cat_raw = rec.get("category")
            cat_ok = isinstance(cat_raw, str) and bool(cat_raw.strip())
            if "category" in rec and not cat_ok:
                reasons.append("invalid-category")
            category = cat_raw.strip() if cat_ok else "unknown"

            prompt = rec.get("prompt")
            output = rec.get("output")
            prompt_ok = isinstance(prompt, str) and bool(prompt.strip())
            output_ok = isinstance(output, str) and bool(output.strip())
            if "prompt" in rec and not prompt_ok:
                reasons.append("invalid-prompt")
            if "output" in rec and not output_ok:
                reasons.append("invalid-output")

            if id_ok and rid_raw in seen_ids:
                reasons.append(f"duplicate-id:{rid_raw}")
                record_failure(rid, category, reasons)
                continue
            if id_ok:
                seen_ids.add(rid_raw)

            manual = False
            notes: list[str] = []
            if prompt_ok and output_ok:
                result = verify_record(category, prompt, output, cfg, env)
                reasons.extend(result["reasons"])
                notes = result["notes"]
                manual = result["manual_review"]
                if any(r.startswith("repo-reconstruction-impossible") for r in result["reasons"]):
                    manual = True
            elif "prompt" in rec or "output" in rec:
                # invalid/missing fields already recorded; nothing safe to check
                pass

            if notes:
                frep["warnings"].append({"id": rid, "line": lineno, "category": category, "notes": notes})

            if reasons:
                record_failure(rid, category, reasons, manual=manual)
            else:
                frep["by_category"].setdefault(category, {"pass": 0, "fail": 0})
                frep["by_category"][category]["pass"] += 1
                frep["accepted"] += 1
                accepted_total += 1
                row = dict(rec)
                row["verification"] = VERIFICATION_TAG
                accepted_rows.append(row)

    report = {
        "version": REPORT_VERSION,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "inputs": [rel(p) for p in input_paths],
        "accepted_file": rel(args.accepted),
        "execution_skipped": cfg.no_exec,
        "environment": {
            "python": sys.version.split()[0],
            "bash": env["bash"],
            "pytest_available": env["pytest_available"],
            "coding_timeout_seconds": cfg.timeout,
            "repo_timeout_seconds": cfg.repo_timeout,
        },
        "summary": {
            "total": total,
            "accepted": accepted_total,
            "rejected": total - accepted_total,
            "reason_counts": dict(sorted(reason_counts.items())),
        },
        "files": files_report,
        "manual_review": manual_review,
        "accepted_ids": [str(r.get("id")) for r in accepted_rows],
        "limits": LIMITS,
    }

    try:
        args.accepted.parent.mkdir(parents=True, exist_ok=True)
        with args.accepted.open("w", encoding="utf-8", newline="\n") as fh:
            for row in accepted_rows:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    except OSError as exc:
        print(f"error writing outputs: {exc}", file=sys.stderr)
        return 1

    for key, frep in files_report.items():
        print(f"{key}: total={frep['total']} accepted={frep['accepted']} rejected={frep['rejected']}"
              + ("" if frep["exists"] else " (missing)"))
    print(f"accepted {accepted_total}/{total} -> {args.accepted}")
    print(f"report -> {args.out}")
    return 0 if accepted_rows else 1


if __name__ == "__main__":
    raise SystemExit(main())
