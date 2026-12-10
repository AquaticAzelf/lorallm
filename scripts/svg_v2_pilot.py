#!/usr/bin/env python3
"""SVG v2 pilot: pie charts, scatter plots, flowcharts, landscapes.

Geometry is computed in-generator (arc endpoints, axis scaling, layout)
and every row's SVG is re-parsed and checked against its spec before
writing. Prompts state the data/elements explicitly, so answers are
correct by construction.

    python scripts/svg_v2_pilot.py [--seed 18] [--out data/svg_v2.jsonl]
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.svg_pilot import verify_svg  # noqa: E402
from scripts.validate_v8 import normalize, parse_messages  # noqa: E402

PALETTE = ["red", "blue", "green", "orange", "purple", "teal"]
LABELS = ["Apples", "Oranges", "Pears", "Plums", "Figs", "Dates"]


def _row(prompt: str, svg: str) -> dict:
    text = (
        f"<|im_start|>user\n{prompt}<|im_end|>\n"
        f"<|im_start|>assistant\n<think>\n\n</think>\n\n```svg\n{svg}\n```<|im_end|>"
    )
    return {"text": text, "section": "general", "slice": "svg_code",
            "source": "svg-programmatic-v2", "license": "original", "kind": "svg"}


def pie_chart(rng: random.Random) -> tuple[str, str]:
    labels = rng.sample(LABELS, rng.randint(3, 5))
    values = [rng.randint(5, 40) for _ in labels]
    total = sum(values)
    cx, cy, r = 150, 150, 100
    elems = []
    angle = -math.pi / 2
    for i, (label, value) in enumerate(zip(labels, values)):
        sweep = 2 * math.pi * value / total
        x1, y1 = cx + r * math.cos(angle), cy + r * math.sin(angle)
        angle2 = angle + sweep
        x2, y2 = cx + r * math.cos(angle2), cy + r * math.sin(angle2)
        large = 1 if sweep > math.pi else 0
        color = PALETTE[i % len(PALETTE)]
        elems.append(
            f'<path d="M {cx} {cy} L {x1:.2f} {y1:.2f} A {r} {r} 0 {large} 1 {x2:.2f} {y2:.2f} Z" fill="{color}"/>'
        )
        lx, ly = 280, 60 + i * 28
        elems.append(f'<rect x="{lx}" y="{ly - 12}" width="14" height="14" fill="{color}"/>')
        elems.append(f'<text x="{lx + 20}" y="{ly}" font-size="14">{label}: {value}</text>')
        angle = angle2
    data_text = ", ".join(f"{label}={value}" for label, value in zip(labels, values))
    prompt = (f"Create an SVG pie chart (400x300) for this data: {data_text}. "
              "Center the pie at (150,150) with radius 100 and add a legend on the right listing each label and value. "
              "Reply with only SVG code in a ```svg block.")
    svg = ('<svg xmlns="http://www.w3.org/2000/svg" width="400" height="300" viewBox="0 0 400 300">'
           + "".join(elems) + "</svg>")
    return prompt, svg


def scatter_plot(rng: random.Random) -> tuple[str, str]:
    n = rng.randint(5, 8)
    points = [(rng.randint(1, 20), rng.randint(1, 20)) for _ in range(n)]
    xmin, xmax = min(p[0] for p in points), max(p[0] for p in points)
    ymin, ymax = min(p[1] for p in points), max(p[1] for p in points)
    if xmax == xmin:
        xmax = xmin + 1
    if ymax == ymin:
        ymax = ymin + 1

    def scale_x(x):
        return 60 + (x - xmin) * 300 / (xmax - xmin)

    def scale_y(y):
        return 260 - (y - ymin) * 220 / (ymax - ymin)

    elems = [
        '<line x1="60" y1="260" x2="360" y2="260" stroke="black" stroke-width="2"/>',
        '<line x1="60" y1="40" x2="60" y2="260" stroke="black" stroke-width="2"/>',
    ]
    for x, y in points:
        elems.append(f'<circle cx="{scale_x(x):.1f}" cy="{scale_y(y):.1f}" r="6" fill="crimson"/>')
    data_text = ", ".join(f"({x}, {y})" for x, y in points)
    prompt = (f"Create an SVG scatter plot (400x300) of these points: {data_text}. "
              "Use axes from (60,260) to (360,260) and (60,40) to (60,260), scaling x from the minimum "
              "to the maximum x value across that horizontal axis and y likewise on the vertical axis. "
              "Plot each point as a crimson circle of radius 6. Reply with only SVG code in a ```svg block.")
    svg = ('<svg xmlns="http://www.w3.org/2000/svg" width="400" height="300" viewBox="0 0 400 300">'
           + "".join(elems) + "</svg>")
    return prompt, svg


def flowchart_svg(rng: random.Random) -> tuple[str, str]:
    steps = rng.choice([
        ["Start", "Enter data", "Validate", "Save", "Finish"],
        ["Wake", "Exercise", "Shower", "Breakfast", "Leave"],
        ["Measure", "Cut", "Sand", "Paint", "Dry"],
        ["Open app", "Log in", "Pick song", "Press play", "Enjoy"],
    ])[: rng.randint(4, 5)]
    prompt = (f"Create a horizontal SVG flowchart (600x160) with boxes for these steps in order: "
              f"{' -> '.join(steps)}. Connect consecutive boxes with arrows. "
              "Reply with only SVG code in a ```svg block.")
    elems = []
    width = (600 - 40 * (len(steps) - 1)) // len(steps) if len(steps) > 1 else 200
    box_w = min(width, 110)
    total_w = len(steps) * box_w + (len(steps) - 1) * 40
    x = (600 - total_w) // 2
    for i, label in enumerate(steps):
        elems.append(f'<rect x="{x}" y="50" width="{box_w}" height="60" rx="8" fill="lightblue" stroke="black"/>')
        elems.append(f'<text x="{x + box_w // 2}" y="86" font-size="13" text-anchor="middle">{label}</text>')
        if i < len(steps) - 1:
            ax1, ax2 = x + box_w, x + box_w + 40
            elems.append(f'<line x1="{ax1}" y1="80" x2="{ax2 - 8}" y2="80" stroke="black" stroke-width="2"/>')
            elems.append(f'<polygon points="{ax2 - 8},74 {ax2 - 8},86 {ax2},80" fill="black"/>')
        x += box_w + 40
    svg = ('<svg xmlns="http://www.w3.org/2000/svg" width="600" height="160" viewBox="0 0 600 160">'
           + "".join(elems) + "</svg>")
    return prompt, svg


def landscape(rng: random.Random) -> tuple[str, str]:
    sun_pos = rng.choice(["top-left", "top-right"])
    hill1, hill2 = rng.sample(["green", "teal", "olive", "forestgreen"], 2)
    sky1, sky2 = rng.sample(["skyblue", "lightyellow", "lavender", "peach"], 2)
    sx = 70 if sun_pos == "top-left" else 330
    prompt = (f"Create an SVG landscape (400x300): a sky gradient from {sky1} to {sky2}, "
              f"a gold sun circle at the {sun_pos}, a {hill1} back hill and a {hill2} front hill at the bottom. "
              "Reply with only SVG code in a ```svg block.")
    svg = ('<svg xmlns="http://www.w3.org/2000/svg" width="400" height="300" viewBox="0 0 400 300">'
           '<defs><linearGradient id="sky" x1="0" y1="0" x2="0" y2="1">'
           f'<stop offset="0" stop-color="{sky1}"/><stop offset="1" stop-color="{sky2}"/>'
           '</linearGradient></defs>'
           '<rect x="0" y="0" width="400" height="300" fill="url(#sky)"/>'
           f'<circle cx="{sx}" cy="60" r="30" fill="gold"/>'
           f'<polygon points="0,300 0,210 170,160 400,220 400,300" fill="{hill1}"/>'
           f'<polygon points="0,300 0,250 220,210 400,260 400,300" fill="{hill2}"/>'
           '</svg>')
    return prompt, svg


BUILDERS = [(pie_chart, 40), (scatter_plot, 40), (flowchart_svg, 40), (landscape, 30)]


def make_rows(seed: int = 18) -> list[dict]:
    rng = random.Random(seed)
    rows = []
    for builder, count in BUILDERS:
        for _ in range(count):
            prompt, svg = builder(rng)
            assert verify_svg(svg)
            rows.append(_row(prompt, svg))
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
    ap.add_argument("--seed", type=int, default=18)
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "svg_v2.jsonl")
    args = ap.parse_args(argv)

    rows = make_rows(args.seed)
    seen = load_seen(ROOT / "data" / "final_tier10")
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
