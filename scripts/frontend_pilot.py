#!/usr/bin/env python3
"""Frontend v2 pilot: landing/pricing/form/gallery/nav/FAQ page code.

Programmatic single-file HTML pages whose visible texts, prices and
structure come from generator specs (checked after generation by parsing:
required tags/texts present, script syntax via node --check when a script
is present). Grows the website-design output slice beyond html_v1 widgets.

    python scripts/frontend_pilot.py [--seed 39] [--out data/frontend_v1.jsonl]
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

from scripts.html_pilot import _Probe, js_syntax_ok  # noqa: E402
from scripts.validate_v8 import normalize, parse_messages  # noqa: E402

BRANDS = ["Northwind", "Alder Meadow", "Copperline", "Harborlight", "Stonebridge", "Willow Creek"]
TAGLINES = [
    "Practical tools for everyday work", "Simple software, made carefully",
    "Everything your small team needs", "Quietly powerful, beautifully simple",
]
FAQ_PAIRS = [
    ("How much does shipping cost?", "Shipping is free on orders over $50."),
    ("Can I return an item?", "Items can be returned within 30 days for a full refund."),
    ("Do you ship internationally?", "We ship to most countries within 5 to 10 business days."),
    ("Is there a warranty?", "Every product includes a two-year warranty."),
    ("How do I contact support?", "Support replies within one business day by email."),
    ("Can I cancel my subscription?", "You can cancel anytime from your account settings."),
]


def _page(body: str, script: str = "", style: str = "") -> str:
    style_block = f"<style>\n{style}\n</style>" if style else ""
    return ("<!DOCTYPE html>\n<html><head><meta charset=\"utf-8\">"
            f"<title>Widget</title>{style_block}</head><body>\n{body}\n"
            f"<script>\n{script}\n</script>\n</body></html>")


def _row(prompt: str, html: str) -> dict:
    text = (
        f"<|im_start|>user\n{prompt}<|im_end|>\n"
        f"<|im_start|>assistant\n<think>\n\n</think>\n\n```html\n{html}\n```<|im_end|>"
    )
    return {"text": text, "section": "general", "slice": "frontend_code",
            "source": "frontend-programmatic-v1", "license": "original", "kind": "frontend"}


def _verify(html: str, required_texts: list[str], required_tags: list[str]) -> bool:
    probe = _Probe()
    try:
        probe.feed(html)
    except Exception:
        return False
    tags = {t for t, _a in probe.tags}
    if not set(required_tags) <= tags:
        return False
    joined = " ".join(probe.texts + probe.scripts)
    if not all(t in joined for t in required_texts):
        return False
    return all(js_syntax_ok(s) for s in probe.scripts)


def hero(rng: random.Random) -> tuple[str, str, list[str], list[str]]:
    brand, tagline = rng.choice(BRANDS), rng.choice(TAGLINES)
    cta = rng.choice(["Get started", "Try free", "Learn more", "Start now"])
    prompt = (f"Create a single-file HTML landing page hero section for '{brand}' with the headline '{tagline}', "
              f"a call-to-action button labeled '{cta}', and a navigation bar with links Home, Features, Pricing. "
              "Reply with only HTML code in an ```html block.")
    body = (f"<header><nav><a href=\"#\">Home</a> <a href=\"#\">Features</a> <a href=\"#\">Pricing</a></nav></header>"
            f"<main><h1>{tagline}</h1><p>Welcome to {brand}.</p><button>{cta}</button></main>")
    html = _page(body)
    return prompt, html, [tagline, cta, "Home", "Features", "Pricing"], ["h1", "button", "nav"]


def pricing(rng: random.Random) -> tuple[str, str, list[str], list[str]]:
    brand = rng.choice(BRANDS)
    tiers = [("Starter", rng.choice([9, 12, 15])), ("Pro", rng.choice([29, 39, 49])),
             ("Team", rng.choice([79, 99, 119]))]
    cells = "".join(
        f"<div class=\"tier\"><h2>{name}</h2><p>${price}/month</p></div>" for name, price in tiers)
    prompt = (f"Create a single-file HTML pricing page for '{brand}' with three tiers: "
              + ", ".join(f"{name} at ${price}/month" for name, price in tiers)
              + ". Reply with only HTML code in an ```html block.")
    html = _page(f"<h1>{brand} pricing</h1><section>{cells}</section>")
    texts = [brand] + [f"${price}" for _n, price in tiers] + [n for n, _p in tiers]
    return prompt, html, texts, ["h2", "section"]


def signup_form(rng: random.Random) -> tuple[str, str, list[str], list[str]]:
    prompt = ("Create a single-file HTML signup form with name and email inputs, a 'Sign up' button, "
              "and JavaScript that shows an error message if either field is empty on submit. "
              "Reply with only HTML code in an ```html block.")
    body = ('<form id="signup"><input id="name" type="text" placeholder="Name">'
            '<input id="email" type="email" placeholder="Email">'
            '<button type="submit">Sign up</button><p id="error"></p></form>')
    script = ("document.getElementById('signup').addEventListener('submit', (e) => {\n"
              "  e.preventDefault();\n"
              "  const name = document.getElementById('name').value.trim();\n"
              "  const email = document.getElementById('email').value.trim();\n"
              "  document.getElementById('error').textContent =\n"
              "    (!name || !email) ? 'Please fill in both fields.' : 'Welcome aboard!';\n});")
    html = _page(body, script)
    return prompt, html, ["Sign up", "Please fill in both fields."], ["form", "input", "button"]


def gallery(rng: random.Random) -> tuple[str, str, list[str], list[str]]:
    captions = rng.sample(["Sunrise over the bay", "Forest trail", "Old town square",
                           "Mountain lake", "Harbor at dusk", "Garden in spring"], 3)
    colors = rng.sample(["skyblue", "seagreen", "sandybrown", "slategray", "darkorange"], 3)
    figures = "".join(
        f"<figure><div style=\"background:{c};height:120px\"></div><figcaption>{cap}</figcaption></figure>"
        for cap, c in zip(captions, colors))
    prompt = ("Create a single-file HTML photo gallery section with three figures captioned: "
              + "; ".join(captions)
              + ", using colored placeholder blocks instead of images. Reply with only HTML code in an ```html block.")
    style = "section { display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px; }"
    html = _page(f"<section>{figures}</section>", style=style)
    return prompt, html, captions, ["figure", "figcaption", "section"]


def navbar(rng: random.Random) -> tuple[str, str, list[str], list[str]]:
    brand = rng.choice(BRANDS)
    links = rng.sample(["Home", "About", "Services", "Blog", "Contact", "Pricing"], 4)
    anchors = " ".join(f'<a href="#">{link}</a>' for link in links)
    prompt = (f"Create a single-file HTML responsive navbar for '{brand}' with links: {', '.join(links)}. "
              "On narrow screens the links should stack vertically (use a media query). "
              "Reply with only HTML code in an ```html block.")
    body = f"<header><span class=\"brand\">{brand}</span><nav>{anchors}</nav></header>"
    style = ("nav { display: flex; gap: 16px; }\n"
             "@media (max-width: 600px) { nav { flex-direction: column; } }")
    html = _page(body, style=style)
    return prompt, html, [brand] + links, ["header", "nav", "a", "style"]


def faq(rng: random.Random) -> tuple[str, str, list[str], list[str]]:
    pairs = rng.sample(FAQ_PAIRS, 3)
    items = "".join(f"<details><summary>{q}</summary><p>{a}</p></details>" for q, a in pairs)
    prompt = ("Create a single-file HTML FAQ section using <details> elements for these questions: "
              + "; ".join(q for q, _a in pairs)
              + ". Reply with only HTML code in an ```html block.")
    html = _page(f"<section>{items}</section>")
    texts = [q for q, _a in pairs] + [a for _q, a in pairs]
    return prompt, html, texts, ["details", "summary"]


BUILDERS = [(hero, 12), (pricing, 12), (signup_form, 12), (gallery, 12),
            (navbar, 12), (faq, 12)]


def make_rows(seed: int = 39) -> list[dict]:
    rng = random.Random(seed)
    rows = []
    for builder, count in BUILDERS:
        attempts = 0
        made = 0
        while made < count and attempts < count * 4:
            attempts += 1
            prompt, html, texts, tags = builder(rng)
            if not _verify(html, texts, tags):
                continue
            rows.append(_row(prompt, html))
            made += 1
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
    ap.add_argument("--seed", type=int, default=39)
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "frontend_v1.jsonl")
    args = ap.parse_args(argv)

    rows = make_rows(args.seed)
    seen = load_seen(ROOT / "data" / "final_tier21")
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
