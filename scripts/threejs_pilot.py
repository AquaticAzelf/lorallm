#!/usr/bin/env python3
"""Three.js code-generation pilot rows: scenes correct by construction.

Programmatic Three.js snippets (grids, sphere rows, pyramids, rotating
cube, pendulum) whose geometry/animation parameters are computed in the
generator; every row's code is syntax-checked with `node --check` when
node is available. Prompts fully specify the scene so the code is a
correct-by-construction answer — the 3D sibling of svg_pilot rows.

    python scripts/threejs_pilot.py [--seed 13] [--out data/threejs_v1.jsonl]
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.validate_v8 import normalize, parse_messages  # noqa: E402

HEADER = """import * as THREE from 'three';

const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(60, innerWidth / innerHeight, 0.1, 1000);
camera.position.set(6, 5, 9);
const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setSize(innerWidth, innerHeight);
document.body.appendChild(renderer.domElement);

const light = new THREE.DirectionalLight(0xffffff, 2);
light.position.set(5, 10, 7);
scene.add(light);
scene.add(new THREE.AmbientLight(0xffffff, 0.4));
"""

FOOTER = """
function animate() {
  requestAnimationFrame(animate);
  renderer.render(scene, camera);
}
animate();
"""


def _row(prompt: str, code: str) -> dict:
    text = (
        f"<|im_start|>user\n{prompt}<|im_end|>\n"
        f"<|im_start|>assistant\n<think>\n\n</think>\n\n```javascript\n{code}\n```<|im_end|>"
    )
    return {"text": text, "section": "general", "slice": "threejs_code",
            "source": "threejs-programmatic-v1", "license": "original", "kind": "threejs"}


def grid_boxes(rng: random.Random) -> tuple[str, str]:
    nx, ny = rng.randint(2, 5), rng.randint(2, 5)
    spacing = rng.choice([1.5, 2, 2.5])
    color = rng.choice(["0xff4444", "0x4488ff", "0x44cc66", "0xffaa22"])
    prompt = (f"Write Three.js code that creates a {nx} by {ny} grid of {color} boxes "
              f"spaced {spacing} units apart, centered at the origin. Reply with only JavaScript code in a ```javascript block.")
    code = HEADER + f"""
const geometry = new THREE.BoxGeometry(1, 1, 1);
const material = new THREE.MeshStandardMaterial({{ color: {color} }});
for (let i = 0; i < {nx}; i++) {{
  for (let j = 0; j < {ny}; j++) {{
    const mesh = new THREE.Mesh(geometry, material);
    mesh.position.set((i - ({nx} - 1) / 2) * {spacing}, (j - ({ny} - 1) / 2) * {spacing}, 0);
    scene.add(mesh);
  }}
}}
""" + FOOTER
    return prompt, code.strip()


def spheres_row(rng: random.Random) -> tuple[str, str]:
    n = rng.randint(3, 7)
    radius = rng.choice([0.4, 0.5, 0.8])
    spacing = rng.choice([1.5, 2])
    prompt = (f"Write Three.js code that creates a row of {n} spheres of radius {radius} "
              f"spaced {spacing} units apart along the x-axis, centered at the origin. "
              "Reply with only JavaScript code in a ```javascript block.")
    code = HEADER + f"""
const geometry = new THREE.SphereGeometry({radius}, 32, 16);
const material = new THREE.MeshStandardMaterial({{ color: 0x3366cc }});
for (let i = 0; i < {n}; i++) {{
  const mesh = new THREE.Mesh(geometry, material);
  mesh.position.set((i - ({n} - 1) / 2) * {spacing}, 0, 0);
  scene.add(mesh);
}}
""" + FOOTER
    return prompt, code.strip()


def pyramid(rng: random.Random) -> tuple[str, str]:
    layers = rng.randint(2, 4)
    prompt = (f"Write Three.js code that builds a pyramid of boxes with {layers} layers: "
              f"the bottom layer is a {layers}x{layers} grid, each higher layer one smaller in each "
              "dimension, boxes of size 1 with a 0.1 gap. Reply with only JavaScript code in a ```javascript block.")
    code = HEADER + f"""
const geometry = new THREE.BoxGeometry(1, 1, 1);
const material = new THREE.MeshStandardMaterial({{ color: 0xcc8844 }});
for (let layer = 0; layer < {layers}; layer++) {{
  const count = {layers} - layer;
  for (let i = 0; i < count; i++) {{
    for (let j = 0; j < count; j++) {{
      const mesh = new THREE.Mesh(geometry, material);
      mesh.position.set((i - (count - 1) / 2) * 1.1, layer * 1.1, (j - (count - 1) / 2) * 1.1);
      scene.add(mesh);
    }}
  }}
}}
""" + FOOTER
    return prompt, code.strip()


def rotating_cube(rng: random.Random) -> tuple[str, str]:
    size = rng.choice([1, 1.5, 2])
    rx, ry = rng.choice([0.01, 0.02]), rng.choice([0.01, 0.015, 0.03])
    prompt = (f"Write Three.js code with a single cube of size {size} that rotates continuously "
              f"(rotation.x += {rx} and rotation.y += {ry} per frame) in the animation loop. "
              "Reply with only JavaScript code in a ```javascript block.")
    code = HEADER + f"""
const cube = new THREE.Mesh(
  new THREE.BoxGeometry({size}, {size}, {size}),
  new THREE.MeshStandardMaterial({{ color: 0x8844cc }})
);
scene.add(cube);
""" + FOOTER.replace(
        "function animate() {\n  requestAnimationFrame(animate);",
        f"function animate() {{\n  requestAnimationFrame(animate);\n  cube.rotation.x += {rx};\n  cube.rotation.y += {ry};")
    return prompt, code.strip()


def pendulum(rng: random.Random) -> tuple[str, str]:
    length, amplitude = rng.choice([3, 4, 5]), rng.choice([0.5, 0.8])
    prompt = (f"Write Three.js code that animates a pendulum: a rod of length {length} pivoting at the top, "
              f"swinging with angle {amplitude} * sin(time) radians. Reply with only JavaScript code in a ```javascript block.")
    code = HEADER + f"""
const pivot = new THREE.Group();
pivot.position.set(0, 4, 0);
scene.add(pivot);
const rod = new THREE.Mesh(
  new THREE.CylinderGeometry(0.05, 0.05, {length}, 8),
  new THREE.MeshStandardMaterial({{ color: 0x888888 }})
);
rod.position.y = -{length} / 2;
pivot.add(rod);
const bob = new THREE.Mesh(
  new THREE.SphereGeometry(0.35, 24, 16),
  new THREE.MeshStandardMaterial({{ color: 0xff3344 }})
);
bob.position.y = -{length};
pivot.add(bob);
""" + FOOTER.replace(
        "function animate() {\n  requestAnimationFrame(animate);",
        f"function animate() {{\n  requestAnimationFrame(animate);\n  pivot.rotation.z = {amplitude} * Math.sin(performance.now() * 0.001);")
    return prompt, code.strip()


BUILDERS = [(grid_boxes, 20), (spheres_row, 15), (pyramid, 15),
            (rotating_cube, 10), (pendulum, 10)]


def check_js_syntax(code: str) -> bool:
    node = shutil.which("node")
    if node is None:
        return code.count("{") == code.count("}")
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "scene.mjs"
        path.write_text(code, encoding="utf-8")
        proc = subprocess.run([node, "--check", str(path)],
                              capture_output=True, text=True, timeout=30)
    return proc.returncode == 0


def make_rows(seed: int = 13) -> list[dict]:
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
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "threejs_v1.jsonl")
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
