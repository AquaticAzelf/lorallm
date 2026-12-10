#!/usr/bin/env python3
"""Self-generation pilot: verified tool-envelope rows from our own model.

Generates candidate tool calls with the current best checkpoint (base +
adapter, 4-bit local inference via frontier_lite's patched loader) on fresh
programmatic prompts with known intended envelopes, keeps only outputs that
pass strict schema validation AND intended-argument grounding, drops any
prompt colliding with existing train/held-out first prompts, and writes
kept ChatML rows to data/selfgen_v1.jsonl.

    python scripts/selfgen_pilot.py [--per-tool 24] [--seed 7]

Plan: docs/superpowers/plans/2026-12-10-selfmod-verified-loop-plan.md
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.tool_schemas import validate_tool_call  # noqa: E402
from scripts.validate_v8 import normalize, parse_messages  # noqa: E402

DEFAULT_ADAPTER = (
    ROOT / ".superpowers" / "kaggle-v9-4b-control-output" / "lorallm_full"
    / "trainer" / "checkpoint-1750"
)
SNAP_GLOB = (
    Path.home() / ".cache" / "huggingface" / "hub"
    / "models--huihui-ai--Huihui-Qwen3.5-4B-abliterated" / "snapshots"
)

_SUBJECTS = [
    "copper rain chain for a downspout", "insulated lunch tote leakproof lining",
    "reusable pet hair remover roller", "waterproof shoe covers for rain",
    "folding travel guitar stand", "solar garden path lights",
    "noise cancelling earbuds for flights", "bamboo toothbrush holder",
    "leakproof water bottle for hiking", "ergonomic desk chair cushion",
    "portable espresso maker for camping", "cotton canvas tote bag",
    "led desk lamp with adjustable arm", "stainless steel lunch box",
    "wireless doorbell chime", "electric pencil sharpener",
    "memory foam neck pillow", "glass food storage containers",
    "outdoor thermometer hygrometer", "car vacuum cleaner cordless",
    "pet hair remover for sofas", "reusable silicone food wraps",
    "magnetic knife strip for wall", "adjustable laptop stand aluminum",
    "waterproof phone pouch for swimming", "yoga mat non slip thick",
    "plant spray bottle mister", "bike phone mount shockproof",
    "collapsible water bucket for camping", "usb charging cable braided",
    "desk organizer wooden tray", "insulated tumbler with straw",
    "garden kneeler pad foam", "shoe rack three tier",
    "electric lint remover fabric", "travel toiletry bag hanging",
]
_DOMAINS = [
    "harborpaper.example", "example.com", "gardenarbor.example",
    "northwind.example", "kitchenjoy.example", "trailhead.example",
    "bookhaven.example", "petparcel.example", "citylights.example",
    "workshopway.example",
]
_PATHS = [
    "guide", "article", "product", "news", "review", "tutorial",
    "catalog", "story", "update", "faq", "page", "post",
]
_PHRASES = [
    "free shipping", "return policy", "opening hours", "in stock",
    "warranty", "size guide", "price list", "customer reviews",
    "delivery options", "contact details", "privacy policy",
    "terms and conditions", "refund policy", "member discounts",
    "store locator", "parking information", "gift wrapping",
    "product manual", "care instructions", "assembly guide",
    "spare parts", "checkout help", "track your order", "gift cards",
]
_OBJECTIVES = [
    "the pricing details", "the warranty terms", "shipping options",
    "the return policy", "product dimensions", "customer reviews",
    "the opening hours", "payment methods", "installation steps",
    "care instructions", "available colors", "delivery times",
    "the cancellation policy", "discount offers", "product materials",
    "sound quality", "battery life", "water resistance",
    "age recommendations", "the ingredients list", "safety warnings",
    "maintenance tips", "privacy details", "contact information",
]
_NAMES = [
    "shopping list", "watering rota", "packing checklist",
    "car maintenance log", "reading list", "gift ideas", "recipe box",
    "garden plan", "workout log", "budget tracker", "travel itinerary",
    "book club notes", "pet care notes", "home repairs", "study plan",
    "meal planner", "plant inventory", "bike maintenance",
    "photo albums index", "journal prompts", "meeting notes",
    "password hints", "wish list", "holiday cards list", "tool inventory",
    "pantry inventory", "exercise routine", "music practice log",
]
_CONTENTS = [
    "Buy milk, eggs, and bread on Saturday.",
    "Water the tomatoes every morning before work.",
    "Book the train tickets for Friday evening.",
    "Renew the library books before Thursday.",
    "Charge the spare batteries for the camera.",
    "Put the winter coats in the attic box.",
    "Call the plumber about the kitchen tap.",
    "Pack the blue scarf for the trip.",
    "Empty the recycling bin on Wednesday.",
    "Order more bird seed and suet pellets.",
    "Check the smoke alarm batteries this week.",
    "Defrost the freezer on Sunday afternoon.",
    "Book a dentist appointment for next month.",
    "Sharpen the garden shears before pruning.",
    "Save the receipts from the hardware store.",
    "Replace the hall light bulb with a warm one.",
    "Mail the birthday card to Aunt Rosa.",
    "Clean the filters on the air conditioner.",
    "Restock the first aid kit in the hallway.",
    "Move the bike tools to the garage shelf.",
    "Freeze the leftover soup in two containers.",
    "Register the new houseplant in the inventory.",
    "Print the boarding passes for the flight.",
    "Label the storage boxes by room name.",
    "Oil the squeaky door hinge in the kitchen.",
    "Sort the photographs from last summer.",
    "Buy tickets for the community workshop.",
    "Wash the studio aprons before Friday.",
]
_MEMORY_QUERIES = [
    "my favorite color", "my sister's birthday date", "my dog's name",
    "my home town", "whether I am allergic to peanuts",
    "my preferred train seat", "my usual bus route", "my favorite season",
    "my passport expiry year", "my laptop model", "my car color",
    "my houseplant count", "my weekend plans", "my workout schedule",
    "my tea preference", "my shoe size", "my workspace location",
    "my morning routine start time", "my favorite cuisine",
    "my recycling day", "my bike color", "my winter coat size",
    "my preferred holiday destination", "my sleep schedule",
    "my favorite book genre", "my coffee habit",
]
_MEMORY_FACTS = [
    "I prefer window seats on trains.", "My dog is named Biscuit.",
    "I am allergic to peanuts.", "I take the bus to work on weekdays.",
    "My favorite color is teal.", "I wake up at six in the morning.",
    "My sister lives in Bristol.", "I prefer tea without sugar.",
    "I ride a blue bicycle.", "My houseplants are mostly succulents.",
    "I read mystery novels in winter.", "I usually work from home on Fridays.",
    "My car is a silver hatchback.", "I recycle glass every Thursday.",
    "I prefer aisle seats on flights.", "My favorite cuisine is Thai food.",
    "I keep a spare key with my neighbor.", "I exercise twice a week.",
    "My birthday is in April.", "I wear a size ten shoe.",
    "I prefer quiet hotels.", "My laptop is an old ThinkPad.",
    "I grow tomatoes on the balcony.", "I need reminders for recycling day.",
    "My passport expires next year.", "I drink coffee only in the morning.",
]


def _item(prompt: str, tool: str, arguments: dict, required: list[str]) -> dict:
    return {
        "prompt": prompt,
        "tool": tool,
        "arguments": arguments,
        "required": required,
    }


def _url(rng: random.Random) -> str:
    return f"https://{rng.choice(_DOMAINS)}/{rng.choice(_PATHS)}"


def make_tool_prompts(seed: int = 7, per_tool: int = 24) -> list[dict]:
    """Deterministic fresh prompts with known intended envelopes."""
    rng = random.Random(seed)
    seen: set[str] = set()
    out: list[dict] = []

    def take(make_one) -> list[dict]:
        items: list[dict] = []
        local_seen: set[str] = set()
        attempts = 0
        while len(items) < per_tool and attempts < per_tool * 40:
            attempts += 1
            item = make_one()
            if item["prompt"] in seen or item["prompt"] in local_seen:
                continue
            local_seen.add(item["prompt"])
            items.append(item)
        seen.update(local_seen)
        return items

    def search_web():
        subj = rng.choice(_SUBJECTS)
        limit = rng.randint(1, 5)
        prompt = rng.choice([
            f"Search the web for {subj}, showing at most {limit} results.",
            f"Look up {subj} online, showing at most {limit} results.",
            f"Find {subj} on the web, with a limit of {limit} results.",
        ])
        return _item(prompt, "search_web",
                     {"query": subj, "limit": limit}, ["query", "limit"])

    def read_url():
        url, mode = _url(rng), rng.choice(["main", "full"])
        prompt = rng.choice([
            f"Read the page at {url} in {mode} mode.",
            f"Fetch the content of {url} using {mode} mode.",
        ])
        return _item(prompt, "read_url_content",
                     {"url": url, "mode": mode}, ["url", "mode"])

    def find_text():
        url, phrase = _url(rng), rng.choice(_PHRASES)
        prompt = rng.choice([
            f"Find the phrase '{phrase}' on the page at {url}.",
            f"Search the page at {url} for the text '{phrase}'.",
        ])
        return _item(prompt, "find_text_in_url_content",
                     {"url": url, "query": phrase}, ["url", "query"])

    def summarize():
        url, obj = _url(rng), rng.choice(_OBJECTIVES)
        prompt = rng.choice([
            f"Summarize the page at {url}, focusing on {obj}.",
            f"Give me a summary of {url} covering {obj}.",
        ])
        return _item(prompt, "summarize_url_content",
                     {"url": url, "objective": obj}, ["url", "objective"])

    def web_fetch():
        url = _url(rng)
        prompt = rng.choice([
            f"Fetch {url}.",
            f"Download the content of {url}.",
            f"Retrieve the page at {url}.",
        ])
        return _item(prompt, "web_fetch", {"url": url}, ["url"])

    def notes_read():
        name = rng.choice(_NAMES)
        prompt = rng.choice([
            f"Show me the note '{name}'.",
            f"Read the note named {name}.",
            f"Open my note called {name}.",
        ])
        return _item(prompt, "notes_read", {"name": name}, ["name"])

    def notes_write():
        name, content = rng.choice(_NAMES), rng.choice(_CONTENTS)
        prompt = rng.choice([
            f"Save a note named '{name}' with this content: {content}",
            f"Write a note called {name} saying: {content}",
        ])
        return _item(prompt, "notes_write",
                     {"name": name, "content": content}, ["name", "content"])

    def memory_recall():
        query = rng.choice(_MEMORY_QUERIES)
        prompt = rng.choice([
            f"From memory, tell me {query}.",
            f"Recall what I remember about {query}.",
            f"Check my memory for {query}.",
        ])
        return _item(prompt, "memory_recall", {"query": query}, ["query"])

    def memory_remember():
        fact = rng.choice(_MEMORY_FACTS)
        prompt = rng.choice([
            f"Remember this fact: {fact}",
            f"Please remember that {fact[0].lower() + fact[1:]}",
        ])
        lowered = fact[0].lower() + fact[1:] if "Please remember" in prompt else fact
        return _item(prompt.rstrip("."), "memory_remember",
                     {"fact": lowered if lowered.endswith(".") else lowered + "."},
                     ["fact"])

    for make_one in (search_web, read_url, find_text, summarize, web_fetch,
                     notes_read, notes_write, memory_recall, memory_remember):
        out.extend(take(make_one))

    cores = [
        "What is the current time?", "Tell me today's date and time.",
        "What time is it right now?", "Show me the current date and time.",
        "What is today's date?", "Tell me the current time.",
        "What date and time is it now?", "Give me the current time and date.",
    ]
    combos = [
        f"{prefix}{core}{suffix}"
        for prefix in ("", "Please ", "Could you ")
        for core in cores
        for suffix in ("", " Thanks.")
    ]
    rng.shuffle(combos)
    left = per_tool
    for prompt in combos:
        if left <= 0:
            break
        if prompt in seen:
            continue
        seen.add(prompt)
        out.append(_item(prompt, "current_time", {}, []))
        left -= 1

    rng.shuffle(out)
    return out


def _tokens(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def verify_envelope(output: str, expected: dict) -> tuple[bool, str]:
    """Strict schema + intended tool/argument grounding check."""
    text = (output or "").strip()
    if len(text.split()) > 80:
        return False, "too long"
    if "<|im_start|>" in text or "<|im_end|>" in text:
        return False, "fake turn markup"
    try:
        call = json.loads(text)
    except (ValueError, TypeError):
        return False, "not json"
    try:
        validate_tool_call(call)
    except ValueError as exc:
        return False, f"schema: {exc}"
    if call["tool"] != expected["tool"]:
        return False, "wrong tool"
    for key in expected["required"]:
        exp = expected["arguments"][key]
        got = call["arguments"].get(key)
        if isinstance(exp, str):
            if not isinstance(got, str) or not _tokens(exp) <= _tokens(got):
                return False, f"arg mismatch: {key}"
        elif got != exp:
            return False, f"arg mismatch: {key}"
    return True, "ok"


def build_row(prompt: str, output: str, tool: str) -> dict:
    text = (
        f"<|im_start|>user\n{prompt}<|im_end|>\n"
        f"<|im_start|>assistant\n<think>\n\n</think>\n\n{output.strip()}<|im_end|>"
    )
    return {
        "text": text,
        "section": "tools",
        "slice": "tool_valid",
        "source": "selfgen-v1",
        "license": "original",
        "tool": tool,
    }


def render_prompt(prompt: str) -> str:
    return (
        f"<|im_start|>user\n{prompt}<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )


def load_seen_prompts(data_dir: Path) -> set[str]:
    """Normalized first prompts from merged train + all held-out sets."""
    seen: set[str] = set()
    for name in ("train", "eval", "general", "probe"):
        path = data_dir / f"{name}.jsonl"
        if not path.is_file():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                seen.add(normalize(parse_messages(json.loads(line)["text"])[0][1]))
    return seen


def resolve_base(explicit: str | None) -> str:
    if explicit:
        return explicit
    snaps = sorted(p for p in SNAP_GLOB.iterdir() if p.is_dir()) if SNAP_GLOB.is_dir() else []
    if not snaps:
        raise SystemExit(f"no local snapshot under {SNAP_GLOB}; pass --base")
    return str(snaps[0])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--per-tool", type=int, default=24)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--base", default=None)
    ap.add_argument("--adapter", default=str(DEFAULT_ADAPTER))
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-new", type=int, default=64)
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "selfgen_v1.jsonl")
    args = ap.parse_args(argv)

    prompts = make_tool_prompts(seed=args.seed, per_tool=args.per_tool)
    seen = load_seen_prompts(ROOT / "data" / "final_v9_4b")
    fresh = [p for p in prompts if normalize(p["prompt"]) not in seen]
    skipped = len(prompts) - len(fresh)
    print(f"prompts={len(prompts)} skipped_collisions={skipped} fresh={len(fresh)}")

    from scripts import frontier_lite as F

    model, tok = F.load_model_for_eval(
        resolve_base(args.base), args.adapter, 2048, load_in_4bit=True,
    )
    rendered = [render_prompt(p["prompt"]) for p in fresh]
    results = F.generate_texts(
        model, tok, rendered, args.max_new,
        batch_size=args.batch_size, max_seq_len=2048,
    )

    kept: list[dict] = []
    totals: Counter = Counter()
    kept_counts: Counter = Counter()
    reasons: Counter = Counter()
    for prompt, (output, _hit_cap) in zip(fresh, results):
        totals[prompt["tool"]] += 1
        ok, reason = verify_envelope(output, prompt)
        reasons[reason] += 1
        if ok:
            kept_counts[prompt["tool"]] += 1
            kept.append(build_row(prompt["prompt"], output, prompt["tool"]))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8", newline="\n") as handle:
        for row in kept:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")

    print(f"kept={len(kept)}/{len(fresh)} wrote {args.out}")
    for tool in sorted(totals):
        print(f"  {tool}: {kept_counts[tool]}/{totals[tool]}")
    print("reject reasons:", dict(reasons.most_common()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
