#!/usr/bin/env python3
"""OpenSCAD pilot: parametric solid models correct by construction.

Prompts state exact dimensions; generated OpenSCAD uses those literals
(union/difference/rotate constructs per family). No OpenSCAD binary is
installed locally, so verification is structural: balanced brackets,
primitive counts, and every spec dimension present verbatim in the code.
Weaker than render-verification — recorded as such in the build log.

    python scripts/openscad_pilot.py [--seed 25] [--out data/openscad_v1.jsonl]
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.validate_v8 import normalize, parse_messages  # noqa: E402


def box_plate(rng: random.Random) -> tuple[str, str, dict]:
    length, width, height = (rng.randint(20, 120) for _ in range(3))
    prompt = (f"Write OpenSCAD code for a rectangular plate {length} mm long, {width} mm wide, and {height} mm thick, "
              "sitting on the base plane. Reply with only OpenSCAD code in an ```openscad block.")
    code = f"cube([{length}, {width}, {height}]);"
    return prompt, code, {"family": "box_plate", "dims": [length, width, height], "cubes": 1, "cylinders": 0}


def rod(rng: random.Random) -> tuple[str, str, dict]:
    height, radius = rng.randint(30, 150), rng.randint(3, 15)
    prompt = (f"Write OpenSCAD code for a vertical cylinder rod of height {height} mm and radius {radius} mm. "
              "Reply with only OpenSCAD code in an ```openscad block.")
    code = f"cylinder(h = {height}, r = {radius});"
    return prompt, code, {"family": "rod", "dims": [height, radius], "cubes": 0, "cylinders": 1}


def bracket(rng: random.Random) -> tuple[str, str, dict]:
    base_l, base_w, base_h = rng.randint(40, 100), rng.randint(30, 60), rng.randint(5, 12)
    wall_h = rng.randint(30, 80)
    prompt = (f"Write OpenSCAD code for an L-bracket: a base plate {base_l} x {base_w} x {base_h} mm "
              f"with a vertical wall {base_w} mm wide and {wall_h} mm tall at its back edge. "
              "Reply with only OpenSCAD code in an ```openscad block.")
    code = (
        "union() {\n"
        f"  cube([{base_l}, {base_w}, {base_h}]);\n"
        f"  translate([0, {base_w - 5}, 0]) cube([{base_l}, 5, {wall_h}]);\n"
        "}"
    )
    return prompt, code, {"family": "bracket", "dims": [base_l, base_w, base_h, wall_h], "cubes": 2, "cylinders": 0}


def holed_plate(rng: random.Random) -> tuple[str, str, dict]:
    length, width, thick = rng.randint(80, 140), rng.randint(50, 90), rng.randint(4, 10)
    hole_d = rng.choice([6, 8, 10])
    inset = 15
    xs = [inset, length - inset]
    ys = [inset, width - inset]
    prompt = (f"Write OpenSCAD code for a plate {length} x {width} x {thick} mm with four vertical holes of diameter {hole_d} mm "
              f"near the corners, inset {inset} mm from each edge. Reply with only OpenSCAD code in an ```openscad block.")
    holes = "\n".join(
        f"  translate([{x}, {y}, -1]) cylinder(h = {thick + 2}, d = {hole_d});" for x in xs for y in ys
    )
    code = (
        "difference() {\n"
        f"  cube([{length}, {width}, {thick}]);\n"
        f"{holes}\n"
        "}"
    )
    return prompt, code, {"family": "holed_plate", "dims": [length, width, thick, hole_d],
                          "cubes": 1, "cylinders": 4}


def hollow_box(rng: random.Random) -> tuple[str, str, dict]:
    outer = rng.randint(50, 120)
    wall = rng.choice([3, 4, 5, 6])
    inner = outer - 2 * wall
    prompt = (f"Write OpenSCAD code for a hollow cube box with outer size {outer} mm and wall thickness {wall} mm. "
              "Reply with only OpenSCAD code in an ```openscad block.")
    code = (
        "difference() {\n"
        f"  cube([{outer}, {outer}, {outer}]);\n"
        f"  translate([{wall}, {wall}, {wall}]) cube([{inner}, {inner}, {inner}]);\n"
        "}"
    )
    return prompt, code, {"family": "hollow_box", "dims": [outer, wall, inner], "cubes": 2, "cylinders": 0}


BUILDERS = [(box_plate, 14), (rod, 14), (bracket, 14), (holed_plate, 14), (hollow_box, 14)]


def verify_openscad(code: str, spec: dict) -> bool:
    if code.count("{") != code.count("}") or code.count("(") != code.count(")"):
        return False
    if code.count("cube(") != spec["cubes"] or code.count("cylinder(") != spec["cylinders"]:
        return False
    return all(re.search(rf"\b{d}\b", code) for d in spec["dims"])


def _row(prompt: str, code: str) -> dict:
    text = (
        f"<|im_start|>user\n{prompt}<|im_end|>\n"
        f"<|im_start|>assistant\n<think>\n\n</think>\n\n```openscad\n{code}\n```<|im_end|>"
    )
    return {"text": text, "section": "general", "slice": "openscad_code",
            "source": "openscad-programmatic-v1", "license": "original", "kind": "openscad"}


def make_rows(seed: int = 25) -> list[dict]:
    rng = random.Random(seed)
    rows = []
    for builder, count in BUILDERS:
        for _ in range(count):
            prompt, code, spec = builder(rng)
            assert verify_openscad(code, spec), code[:150]
            rows.append(_row(prompt, code))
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
    ap.add_argument("--seed", type=int, default=25)
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "openscad_v1.jsonl")
    args = ap.parse_args(argv)

    rows = make_rows(args.seed)
    seen = load_seen(ROOT / "data" / "final_tier12")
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
