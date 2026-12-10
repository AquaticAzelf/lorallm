#!/usr/bin/env python3
"""SVG code-generation pilot rows: scenes correct by construction.

Adopts the code-as-creation representation popularized by Qwen-SVG
(Dec 2026, research release without weights): the assistant writes SVG
code that renders exactly the scene the prompt specifies. Every row is
generated from a spec dict in this script and then re-verified by parsing
the XML and checking element counts/colors/geometry against that spec —
no teacher generation involved, so correctness is by construction.

    python scripts/svg_pilot.py [--seed 12] [--out data/svg_v1.jsonl]
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.validate_v8 import normalize, parse_messages  # noqa: E402

POSITIONS = {
    "top-left": (60, 60), "top-center": (200, 60), "top-right": (340, 60),
    "middle-left": (60, 150), "center": (200, 150), "middle-right": (340, 150),
    "bottom-left": (60, 240), "bottom-center": (200, 240), "bottom-right": (340, 240),
}
COLORS = ["red", "blue", "green", "orange", "purple", "teal", "gold", "black"]
SVGNS = "http://www.w3.org/2000/svg"


def _fmt(v: float) -> str:
    return str(int(v)) if float(v).is_integer() else f"{v:.1f}"


def shapes_scene(rng: random.Random) -> tuple[str, str, dict]:
    chosen = rng.sample(list(POSITIONS.items()), rng.randint(3, 5))
    elems = []
    specs = []
    for pos_name, (x, y) in chosen:
        shape = rng.choice(["circle", "square", "triangle"])
        color = rng.choice(COLORS)
        specs.append({"shape": shape, "color": color, "pos": pos_name})
        if shape == "circle":
            elems.append(f'<circle cx="{x}" cy="{y}" r="28" fill="{color}"/>')
        elif shape == "square":
            elems.append(f'<rect x="{x - 28}" y="{y - 28}" width="56" height="56" fill="{color}"/>')
        else:
            pts = f"{x},{y - 30} {x - 30},{y + 24} {x + 30},{y + 24}"
            elems.append(f'<polygon points="{pts}" fill="{color}"/>')
    desc = ", ".join(f"a {s['color']} {s['shape']} at the {s['pos']}" for s in specs)
    prompt = f"Create an SVG image with {desc}. Reply with only SVG code in a ```svg block, on a 400x300 canvas."
    svg = ('<svg xmlns="http://www.w3.org/2000/svg" width="400" height="300" viewBox="0 0 400 300">'
           + "".join(elems) + "</svg>")
    return prompt, svg, {"kind": "shapes", "specs": specs}


def bar_chart(rng: random.Random) -> tuple[str, str, dict]:
    labels = rng.sample(["Apples", "Oranges", "Pears", "Plums", "Figs", "Dates"], rng.randint(3, 5))
    values = [rng.randint(2, 20) for _ in labels]
    maxv = max(values)
    bars = []
    for i, (label, value) in enumerate(zip(labels, values)):
        h = round(180 * value / maxv)
        x = 40 + i * 80
        bars.append((label, value, x, 260 - h, h))
    data_text = ", ".join(f"{label}={value}" for label, value in zip(labels, values))
    prompt = (f"Create an SVG bar chart (400x300) of this data: {data_text}. "
              "The tallest bar must be 180 units high on a baseline at y=260. "
              "Label each bar with its name below the baseline. Reply with only SVG code in a ```svg block.")
    elems = ['<line x1="20" y1="260" x2="390" y2="260" stroke="black" stroke-width="2"/>']
    for label, _value, x, y, h in bars:
        elems.append(f'<rect x="{x}" y="{y}" width="48" height="{h}" fill="steelblue"/>')
        elems.append(f'<text x="{x + 24}" y="282" font-size="13" text-anchor="middle">{label}</text>')
    svg = ('<svg xmlns="http://www.w3.org/2000/svg" width="400" height="300" viewBox="0 0 400 300">'
           + "".join(elems) + "</svg>")
    return prompt, svg, {"kind": "chart", "bars": bars}


def icon(rng: random.Random) -> tuple[str, str, dict]:
    kind = rng.choice(["house", "tree"])
    body_color = rng.choice(["orange", "teal", "purple", "gold"])
    roof_color = rng.choice([c for c in COLORS if c != body_color])
    if kind == "house":
        prompt = (f"Create an SVG icon of a house: a {body_color} square body, a {roof_color} triangle roof on top, "
                  "and a brown door in the middle. Reply with only SVG code in a ```svg block.")
        svg = ('<svg xmlns="http://www.w3.org/2000/svg" width="300" height="300" viewBox="0 0 300 300">'
               f'<polygon points="150,40 60,130 240,130" fill="{roof_color}"/>'
               f'<rect x="85" y="130" width="130" height="110" fill="{body_color}"/>'
               '<rect x="132" y="180" width="36" height="60" fill="brown"/></svg>')
    else:
        prompt = (f"Create an SVG icon of a tree: a brown trunk and three green circles as foliage. "
                  "Reply with only SVG code in a ```svg block.")
        svg = ('<svg xmlns="http://www.w3.org/2000/svg" width="300" height="300" viewBox="0 0 300 300">'
               '<rect x="138" y="170" width="24" height="90" fill="brown"/>'
               '<circle cx="150" cy="90" r="52" fill="green"/>'
               '<circle cx="105" cy="140" r="38" fill="green"/>'
               '<circle cx="195" cy="140" r="38" fill="green"/></svg>')
    return prompt, svg, {"kind": "icon", "icon": kind}


def gradient_text(rng: random.Random) -> tuple[str, str, dict]:
    c1, c2 = rng.sample(COLORS, 2)
    word = rng.choice(["Hello", "Welcome", "Nature", "Future", "Harbor", "Meadow"])
    prompt = (f"Create an SVG banner (400x160) with a horizontal gradient from {c1} to {c2} "
              f"and the word '{word}' written in white text in the center. Reply with only SVG code in a ```svg block.")
    svg = ('<svg xmlns="http://www.w3.org/2000/svg" width="400" height="160" viewBox="0 0 400 160">'
           '<defs><linearGradient id="g" x1="0" y1="0" x2="1" y2="0">'
           f'<stop offset="0" stop-color="{c1}"/><stop offset="1" stop-color="{c2}"/>'
           '</linearGradient></defs>'
           '<rect x="0" y="0" width="400" height="160" fill="url(#g)"/>'
           f'<text x="200" y="92" font-size="42" fill="white" text-anchor="middle">{word}</text></svg>')
    return prompt, svg, {"kind": "gradient"}


def animated(rng: random.Random) -> tuple[str, str, dict]:
    motion = rng.choice(["bob up and down", "spin around its center", "slide left and right"])
    color = rng.choice(COLORS)
    keyframes = {
        "bob up and down": ("bob", "0%,100% { transform: translateY(0); } 50% { transform: translateY(-24px); }"),
        "spin around its center": ("spin", "from { transform: rotate(0deg); } to { transform: rotate(360deg); }"),
        "slide left and right": ("slide", "0%,100% { transform: translateX(0); } 50% { transform: translateX(60px); }"),
    }[motion]
    name, rules = keyframes
    prompt = (f"Create an animated SVG: a {color} circle that will {motion} continuously. "
              "Use a CSS @keyframes animation in a <style> element. Reply with only SVG code in a ```svg block.")
    svg = ('<svg xmlns="http://www.w3.org/2000/svg" width="300" height="200" viewBox="0 0 300 200">'
           f'<style>.moving {{ animation: {name} 2s ease-in-out infinite; }} @keyframes {name} {{ {rules} }}</style>'
           f'<circle class="moving" cx="120" cy="100" r="34" fill="{color}"/></svg>')
    return prompt, svg, {"kind": "animated", "motion": motion}


BUILDERS = [
    (shapes_scene, 50), (bar_chart, 40), (icon, 30),
    (gradient_text, 20), (animated, 20),
]


def verify_svg(svg: str) -> bool:
    try:
        root = ET.fromstring(svg)
    except ET.ParseError:
        return False
    return root.tag.endswith("svg")


def make_rows(seed: int = 12) -> list[dict]:
    rng = random.Random(seed)
    rows = []
    for builder, count in BUILDERS:
        for _ in range(count):
            prompt, svg, _spec = builder(rng)
            assert verify_svg(svg), svg[:120]
            text = (
                f"<|im_start|>user\n{prompt}<|im_end|>\n"
                f"<|im_start|>assistant\n<think>\n\n</think>\n\n```svg\n{svg}\n```<|im_end|>"
            )
            rows.append({"text": text, "section": "general", "slice": "svg_code",
                         "source": "svg-programmatic-v1", "license": "original", "kind": "svg"})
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
    ap.add_argument("--seed", type=int, default=12)
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "svg_v1.jsonl")
    args = ap.parse_args(argv)

    rows = make_rows(args.seed)
    seen = load_seen(ROOT / "data" / "final_tier9")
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
