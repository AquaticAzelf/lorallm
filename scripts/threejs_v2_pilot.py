#!/usr/bin/env python3
"""Three.js v2 pilot: solar system, terrain grid, particle field scenes.

Programmatic Three.js snippets with computed parameters (orbit radii and
speeds, terrain segment counts, particle counts), syntax-checked with
`node --check` in the generator. Prompts fully specify the scene.

    python scripts/threejs_v2_pilot.py [--seed 19] [--out data/threejs_v2.jsonl]
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.threejs_pilot import FOOTER, HEADER, check_js_syntax  # noqa: E402
from scripts.validate_v8 import normalize, parse_messages  # noqa: E402

PLANET_COLORS = [0x888888, 0xcc7744, 0x4488ff, 0xffcc66, 0xdd6644]


def solar_system(rng: random.Random) -> tuple[str, str]:
    n = rng.randint(3, 5)
    base_radius = rng.choice([3, 4])
    gap = rng.choice([2, 3])
    planets = []
    for i in range(n):
        radius = base_radius + i * gap
        size = round(0.3 + 0.15 * i, 2)
        speed = round(1.2 / (i + 1), 3)
        planets.append((radius, size, PLANET_COLORS[i % len(PLANET_COLORS)], speed))
    planet_lines = ",\n    ".join(
        f"{{ radius: {r}, size: {s}, color: {c:#x}, speed: {sp} }}" for r, s, c, sp in planets
    )
    prompt = (f"Write Three.js code for a solar system: a glowing sun sphere at the origin and {n} planets "
              f"orbiting in circles of radii {planets[0][0]} to {planets[-1][0]} (step {gap}), each planet in its own "
              "rotating group so they orbit continuously. Reply with only JavaScript code in a ```javascript block.")
    code = HEADER + f"""
const sun = new THREE.Mesh(
  new THREE.SphereGeometry(1.2, 32, 16),
  new THREE.MeshBasicMaterial({{ color: 0xffcc33 }})
);
scene.add(sun);

const planets = [
    {planet_lines}
];
const orbitGroups = planets.map((p) => {{
  const group = new THREE.Group();
  const mesh = new THREE.Mesh(
    new THREE.SphereGeometry(p.size, 24, 16),
    new THREE.MeshStandardMaterial({{ color: p.color }})
  );
  mesh.position.x = p.radius;
  group.add(mesh);
  scene.add(group);
  return group;
}});
""" + FOOTER.replace(
        "function animate() {\n  requestAnimationFrame(animate);",
        "function animate() {\n  requestAnimationFrame(animate);\n"
        "  orbitGroups.forEach((g, i) => { g.rotation.y += planets[i].speed * 0.01; });")
    return prompt, code.strip()


def terrain_grid(rng: random.Random) -> tuple[str, str]:
    segments = rng.choice([24, 32, 48])
    amp = rng.choice([0.8, 1.2])
    prompt = (f"Write Three.js code that creates a terrain plane ({segments}x{segments} segments) whose heights follow "
              f"z = {amp} * sin(x) * cos(y), rendered as a wireframe. Reply with only JavaScript code in a ```javascript block.")
    code = HEADER + f"""
const geometry = new THREE.PlaneGeometry(20, 20, {segments}, {segments});
const positions = geometry.attributes.position;
for (let i = 0; i < positions.count; i++) {{
  const x = positions.getX(i);
  const y = positions.getY(i);
  positions.setZ(i, {amp} * Math.sin(x) * Math.cos(y));
}}
geometry.computeVertexNormals();
const terrain = new THREE.Mesh(
  geometry,
  new THREE.MeshStandardMaterial({{ color: 0x44aa66, wireframe: true }})
);
terrain.rotation.x = -Math.PI / 2;
scene.add(terrain);
""" + FOOTER
    return prompt, code.strip()


def particle_field(rng: random.Random) -> tuple[str, str]:
    count = rng.choice([200, 400, 800])
    spread = rng.choice([10, 15])
    prompt = (f"Write Three.js code that creates a field of {count} randomly distributed points "
              f"in a cube of side {spread} centered at the origin, drawn as small additive points. "
              "Reply with only JavaScript code in a ```javascript block.")
    code = HEADER + f"""
const count = {count};
const positions = new Float32Array(count * 3);
for (let i = 0; i < count; i++) {{
  positions[i * 3] = (Math.random() - 0.5) * {spread};
  positions[i * 3 + 1] = (Math.random() - 0.5) * {spread};
  positions[i * 3 + 2] = (Math.random() - 0.5) * {spread};
}}
const geometry = new THREE.BufferGeometry();
geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
const points = new THREE.Points(geometry, new THREE.PointsMaterial({{ color: 0xffffff, size: 0.08 }}));
scene.add(points);
""" + FOOTER
    return prompt, code.strip()


BUILDERS = [(solar_system, 15), (terrain_grid, 15), (particle_field, 15)]


def _row(prompt: str, code: str) -> dict:
    text = (
        f"<|im_start|>user\n{prompt}<|im_end|>\n"
        f"<|im_start|>assistant\n<think>\n\n</think>\n\n```javascript\n{code}\n```<|im_end|>"
    )
    return {"text": text, "section": "general", "slice": "threejs_code",
            "source": "threejs-programmatic-v2", "license": "original", "kind": "threejs"}


def make_rows(seed: int = 19) -> list[dict]:
    rng = random.Random(seed)
    rows = []
    for builder, count in BUILDERS:
        for _ in range(count):
            prompt, code = builder(rng)
            assert check_js_syntax(code), code[:200]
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
    ap.add_argument("--seed", type=int, default=19)
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "threejs_v2.jsonl")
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
