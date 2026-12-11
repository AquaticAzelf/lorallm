#!/usr/bin/env python3
"""Teacher SVG pilot: Nanbeige-written SVG verified against explicit specs.

Prompts state exact elements (shape/color/position) or chart data; the
teacher (local llama-server, non-thinking) writes the SVG code and the
verifier parses the XML checking element types, fills, approximate
positions and bar-height proportionality against the spec. Only
spec-satisfying code becomes a student row — style diversity from the
teacher, correctness from the checker.

    python scripts/teacher_svg_pilot.py [--seed 28]
Server must be running externally (llama-server, port 18080).
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import teacher_pilot as V1  # noqa: E402
from scripts.svg_pilot import COLORS, POSITIONS  # noqa: E402
from scripts.validate_v8 import normalize, parse_messages  # noqa: E402

LABELS = ["Apples", "Oranges", "Pears", "Plums", "Figs", "Dates"]


def shape_items(rng: random.Random, count: int) -> list[dict]:
    items = []
    for _ in range(count):
        chosen = rng.sample(list(POSITIONS.items()), rng.randint(3, 5))
        specs = []
        for pos_name, (x, y) in chosen:
            specs.append({"shape": rng.choice(["circle", "square", "triangle"]),
                          "color": rng.choice(COLORS), "pos": pos_name, "x": x, "y": y})
        desc = ", ".join(f"a {s['color']} {s['shape']} at the {s['pos']}" for s in specs)
        prompt = (f"Create an SVG image (400x300 canvas) with {desc}. "
                  "Reply with only SVG code in a ```svg block.")
        items.append({"kind": "svg_shapes", "prompt": prompt, "specs": specs})
    return items


def chart_items(rng: random.Random, count: int) -> list[dict]:
    items = []
    for _ in range(count):
        labels = rng.sample(LABELS, rng.randint(3, 5))
        values = [rng.randint(5, 40) for _ in labels]
        data_text = ", ".join(f"{label}={value}" for label, value in zip(labels, values))
        prompt = (f"Create an SVG bar chart (400x300) of this data: {data_text}. "
                  "The tallest bar must be 180 units high on a baseline at y=260, with each bar labeled. "
                  "Reply with only SVG code in a ```svg block.")
        items.append({"kind": "svg_chart", "prompt": prompt,
                      "data": dict(zip(labels, values))})
    return items


def _center(el) -> tuple[float, float]:
    tag = el.tag.split("}")[-1]
    if tag == "circle":
        return float(el.get("cx", 0)), float(el.get("cy", 0))
    if tag == "rect":
        return (float(el.get("x", 0)) + float(el.get("width", 0)) / 2,
                float(el.get("y", 0)) + float(el.get("height", 0)) / 2)
    pts = []
    for tok in re.findall(r"-?\d+\.?\d*", el.get("points", "")):
        pts.append(float(tok))
    xs, ys = pts[0::2], pts[1::2]
    return (sum(xs) / len(xs), sum(ys) / len(ys)) if xs else (0.0, 0.0)


def verify_shapes(svg: str, specs: list[dict]) -> bool:
    try:
        root = ET.fromstring(svg)
    except ET.ParseError:
        return False
    elems = [e for e in root.iter() if e.tag.split("}")[-1] in ("circle", "rect", "polygon")]
    for spec in specs:
        found = False
        for el in elems:
            tag = el.tag.split("}")[-1]
            shape_ok = (
                (spec["shape"] == "circle" and tag == "circle")
                or (spec["shape"] == "square" and tag == "rect")
                or (spec["shape"] == "triangle" and tag == "polygon")
            )
            if not shape_ok or (el.get("fill") or "").lower() != spec["color"]:
                continue
            cx, cy = _center(el)
            if abs(cx - spec["x"]) <= 45 and abs(cy - spec["y"]) <= 45:
                found = True
                break
        if not found:
            return False
    return True


def verify_chart(svg: str, data: dict) -> bool:
    try:
        root = ET.fromstring(svg)
    except ET.ParseError:
        return False
    texts = " ".join("".join(e.itertext()) for e in root.iter() if e.tag.endswith("text"))
    if not all(label in texts for label in data):
        return False
    maxv = max(data.values())
    rects = [e for e in root.iter()
             if e.tag.endswith("rect") and e.get("height") and e.get("fill") not in (None, "white")]
    # bar rects are the tall ones (>=40 units); legend swatches are small
    bars = [e for e in rects if float(e.get("height")) >= 40]
    if len(bars) != len(data):
        return False
    expected_heights = sorted(round(180 * v / maxv) for v in data.values())
    actual_heights = sorted(int(float(e.get("height"))) for e in bars)
    return all(abs(a - e) <= 2 for a, e in zip(actual_heights, expected_heights))


def extract_svg(output: str) -> str | None:
    match = re.search(r"```svg\n(.*?)```", output or "", re.S)
    if match:
        return match.group(1).strip()
    idx = (output or "").find("<svg")
    if idx >= 0:
        end = (output or "").rfind("</svg>")
        if end > idx:
            return (output or "")[idx:end + 6].strip()
    return None


def verify(item: dict, output: str) -> tuple[bool, str, str]:
    svg = extract_svg(output)
    if svg is None:
        return False, "no svg", ""
    if item["kind"] == "svg_shapes":
        if not verify_shapes(svg, item["specs"]):
            return False, "spec mismatch", ""
    elif not verify_chart(svg, item["data"]):
        return False, "chart mismatch", ""
    return True, "ok", f"```svg\n{svg}\n```"


def build_row(item: dict, assistant_text: str) -> dict:
    text = (
        f"<|im_start|>user\n{item['prompt']}<|im_end|>\n"
        f"<|im_start|>assistant\n<think>\n\n</think>\n\n{assistant_text}<|im_end|>"
    )
    return {"text": text, "section": "general", "slice": "svg_code",
            "source": "nanbeige-svg-v1", "license": "original", "kind": "svg"}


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
    ap.add_argument("--seed", type=int, default=28)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--base-url", default="http://127.0.0.1:18080")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "teacher_svg_v1.jsonl")
    args = ap.parse_args(argv)

    rng = random.Random(args.seed)
    items = shape_items(rng, 40) + chart_items(rng, 25)
    seen = load_seen(ROOT / "data" / "final_tier14")
    items = [it for it in items if normalize(it["prompt"]) not in seen]
    print(f"items={len(items)}")

    def run_one(item: dict) -> tuple[dict, bool, str, str]:
        try:
            output = V1.chat(args.base_url, item["prompt"], 700)
        except Exception as exc:  # noqa: BLE001
            return item, False, f"http error: {type(exc).__name__}", ""
        ok, reason, text = verify(item, output)
        return item, ok, reason, text

    kept: list[dict] = []
    totals: Counter = Counter()
    kept_counts: Counter = Counter()
    reasons: Counter = Counter()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for item, ok, reason, text in pool.map(run_one, items):
            totals[item["kind"]] += 1
            reasons[reason] += 1
            if ok:
                kept_counts[item["kind"]] += 1
                kept.append(build_row(item, text))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8", newline="\n") as handle:
        for row in kept:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    print(f"kept={len(kept)}/{len(items)} wrote {args.out}")
    for kind in sorted(totals):
        print(f"  {kind}: {kept_counts[kind]}/{totals[kind]}")
    print("reasons:", dict(reasons.most_common()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
