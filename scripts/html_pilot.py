#!/usr/bin/env python3
"""HTML widget pilot: single-file pages correct by construction.

Programmatic HTML widgets (counter, toggle, todo list, clock, adder)
whose ids, labels, initial values and JS logic are generated from the
same spec the prompt states. Every row is verified structurally (parsed
tags/ids/text) and its script block is syntax-checked with node --check
when node is available.

    python scripts/html_pilot.py [--seed 23] [--out data/html_v1.jsonl]
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import subprocess
import sys
import tempfile
from html.parser import HTMLParser
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.validate_v8 import normalize, parse_messages  # noqa: E402


class _Probe(HTMLParser):
    def __init__(self):
        super().__init__()
        self.tags: list[tuple[str, dict]] = []
        self.texts: list[str] = []
        self.scripts: list[str] = []
        self._in_script = False
        self._buf: list[str] = []

    def handle_starttag(self, tag, attrs):
        self.tags.append((tag, dict(attrs)))
        if tag == "script":
            self._in_script = True
            self._buf = []

    def handle_endtag(self, tag):
        if tag == "script" and self._in_script:
            self.scripts.append("".join(self._buf))
            self._in_script = False

    def handle_data(self, data):
        if self._in_script:
            self._buf.append(data)
        elif data.strip():
            self.texts.append(data.strip())


def js_syntax_ok(js: str) -> bool:
    node = shutil.which("node")
    if node is None:
        return js.count("{") == js.count("}")
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "widget.js"
        path.write_text(js, encoding="utf-8")
        proc = subprocess.run([node, "--check", str(path)],
                              capture_output=True, text=True, timeout=30)
    return proc.returncode == 0


def _page(body: str, script: str) -> str:
    return ("<!DOCTYPE html>\n<html><head><meta charset=\"utf-8\">"
            f"<title>Widget</title></head><body>\n{body}\n<script>\n{script}\n</script>\n</body></html>")


def counter(rng: random.Random) -> tuple[str, str, dict]:
    start, step = rng.randint(0, 50), rng.randint(1, 5)
    prompt = (f"Create a single-file HTML page with a counter starting at {start} and a button labeled 'Increment' "
              f"that adds {step} to the counter on each click. Reply with only HTML code in an ```html block.")
    body = f'<p>Count: <span id="count">{start}</span></p><button id="inc">Increment</button>'
    script = (f"let value = {start};\ndocument.getElementById('inc').addEventListener('click', () => {{\n"
              f"  value += {step};\n  document.getElementById('count').textContent = value;\n}});")
    return prompt, _page(body, script), {"ids": ["count", "inc"], "texts": ["Increment", str(start)]}


def toggle(rng: random.Random) -> tuple[str, str, dict]:
    on, off = rng.choice([("Visible", "Hidden"), ("On", "Off"), ("Open", "Closed")])
    prompt = rng.choice([
        f"Create a single-file HTML page with a paragraph showing '{on}' and a button labeled 'Toggle' "
        f"that switches the paragraph between '{on}' and '{off}'. Reply with only HTML code in an ```html block.",
        f"Make a one-file HTML toggle widget: text '{on}' in a paragraph (id 'msg'), and a 'Toggle' button "
        f"that flips it to '{off}' and back. Reply with only HTML code in an ```html block.",
        f"Build an HTML page where a button labeled Toggle switches a paragraph between '{on}' and '{off}'. "
        "Reply with only HTML code in an ```html block.",
        f"Write a single HTML file: a paragraph with id 'msg' initially '{on}', plus a Toggle button "
        f"that alternates its text between '{on}' and '{off}'. Reply with only HTML code in an ```html block.",
    ])
    body = f'<p id="msg">{on}</p><button id="toggle">Toggle</button>'
    script = (f"let on = true;\ndocument.getElementById('toggle').addEventListener('click', () => {{\n"
              f"  on = !on;\n  document.getElementById('msg').textContent = on ? '{on}' : '{off}';\n}});")
    return prompt, _page(body, script), {"ids": ["msg", "toggle"], "texts": [on, "Toggle"]}


def todo(rng: random.Random) -> tuple[str, str, dict]:
    prompt = rng.choice([
        "Create a single-file HTML page with a text input, an 'Add' button, and an empty list. "
        "Clicking Add appends the input text as a new list item and clears the input. "
        "Reply with only HTML code in an ```html block.",
        "Make a one-file HTML todo widget: a text input (id 'item'), an 'Add' button, and an empty "
        "list (id 'list'). Adding should append the typed text and clear the input. "
        "Reply with only HTML code in an ```html block.",
        "Build an HTML page with an input field and an 'Add' button that adds the entered text to a list below it. "
        "Use a single file. Reply with only HTML code in an ```html block.",
    ])
    body = '<input id="item" type="text"><button id="add">Add</button><ul id="list"></ul>'
    script = ("document.getElementById('add').addEventListener('click', () => {\n"
              "  const input = document.getElementById('item');\n"
              "  const li = document.createElement('li');\n"
              "  li.textContent = input.value;\n"
              "  document.getElementById('list').appendChild(li);\n"
              "  input.value = '';\n});")
    return prompt, _page(body, script), {"ids": ["item", "add", "list"], "texts": ["Add"]}


def clock(rng: random.Random) -> tuple[str, str, dict]:
    prompt = rng.choice([
        "Create a single-file HTML page that displays the current time in an element with id 'clock', "
        "updating every second. Reply with only HTML code in an ```html block.",
        "Make a one-file HTML live clock: an element with id 'clock' showing the current time, refreshed every second. "
        "Reply with only HTML code in an ```html block.",
        "Build an HTML page that shows a ticking clock (element id 'clock') updated once per second. "
        "Reply with only HTML code in an ```html block.",
    ])
    body = '<p id="clock"></p>'
    script = ("function tick() {\n  document.getElementById('clock').textContent = new Date().toLocaleTimeString();\n}\n"
              "tick();\nsetInterval(tick, 1000);")
    return prompt, _page(body, script), {"ids": ["clock"], "texts": []}


def adder(rng: random.Random) -> tuple[str, str, dict]:
    prompt = rng.choice([
        "Create a single-file HTML page with two number inputs (ids 'a' and 'b'), an 'Add' button, "
        "and a result paragraph with id 'sum' that shows the sum of the two inputs. "
        "Reply with only HTML code in an ```html block.",
        "Make a one-file HTML adder: number inputs with ids 'a' and 'b', an 'Add' button, and a paragraph "
        "with id 'sum' displaying their total. Reply with only HTML code in an ```html block.",
        "Build an HTML page that adds two numbers: inputs 'a' and 'b', a button, and a result element 'sum'. "
        "Reply with only HTML code in an ```html block.",
    ])
    body = '<input id="a" type="number"><input id="b" type="number"><button id="add">Add</button><p id="sum"></p>'
    script = ("document.getElementById('add').addEventListener('click', () => {\n"
              "  const a = parseFloat(document.getElementById('a').value) || 0;\n"
              "  const b = parseFloat(document.getElementById('b').value) || 0;\n"
              "  document.getElementById('sum').textContent = a + b;\n});")
    return prompt, _page(body, script), {"ids": ["a", "b", "add", "sum"], "texts": ["Add"]}


BUILDERS = [(counter, 14), (toggle, 12), (todo, 12), (clock, 12), (adder, 12)]


def verify_html(html: str, spec: dict) -> bool:
    probe = _Probe()
    try:
        probe.feed(html)
    except Exception:
        return False
    ids = {attrs.get("id") for _tag, attrs in probe.tags}
    if not set(spec["ids"]) <= ids:
        return False
    if not all(t in probe.texts or any(t in text for text in probe.texts) for t in spec["texts"]):
        return False
    return bool(probe.scripts) and all(js_syntax_ok(s) for s in probe.scripts)


def _row(prompt: str, html: str) -> dict:
    text = (
        f"<|im_start|>user\n{prompt}<|im_end|>\n"
        f"<|im_start|>assistant\n<think>\n\n</think>\n\n```html\n{html}\n```<|im_end|>"
    )
    return {"text": text, "section": "general", "slice": "html_code",
            "source": "html-programmatic-v1", "license": "original", "kind": "html"}


def make_rows(seed: int = 23) -> list[dict]:
    rng = random.Random(seed)
    rows = []
    for builder, count in BUILDERS:
        for _ in range(count):
            prompt, html, spec = builder(rng)
            assert verify_html(html, spec), html[:200]
            rows.append(_row(prompt, html))
    rng.shuffle(rows)
    return rows


def load_seen(data_dir: Path) -> set[str]:
    seen: set[str] = set()
    for name in ("train", "eval", "general", "probe"):
        path = data_dir / f"{name}.jsonl"
        if path.is_file():
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    seen.add(normalize(parse_messages(json.loads(line)["text"])[0][1]))
    return seen


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=23)
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "html_v1.jsonl")
    args = ap.parse_args(argv)

    rows = make_rows(args.seed)
    seen = load_seen(ROOT / "data" / "final_tier11")
    kept, own = [], set()
    for row in rows:
        key = normalize(parse_messages(row["text"])[0][1])
        if key in seen or key in own:
            continue
        own.add(key)
        kept.append(row)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8", newline="\n") as handle:
        for row in kept:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    print(f"kept={len(kept)}/{len(rows)} wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
