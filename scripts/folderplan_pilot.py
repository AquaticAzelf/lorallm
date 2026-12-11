#!/usr/bin/env python3
"""FolderPlan pilot: F1 scaffold-from-spec + F2 structure-maintenance edits.

Programmatic generator (CPU only, no training). Each attempt builds a
ground-truth mini project (2-4 folders, 3-7 small modules with downward-only
imports, plus a generated spec-test file with plain asserts), renders the
reference answer, and then *independently re-parses that answer text* and
verifies it in a fresh temp dir: exact tree match, every file compiles,
imports resolve with no cycles, and the spec tests pass by execution.
F2 rows additionally apply the parsed diff to a temp copy of the original
tree and check that nothing outside the diff scope changed.

Answer format (both families, exactly parseable):
  first a ```tree block listing every relative path, then for each file a
  heading line `### <relative/path.py>` immediately followed by a fenced
  python block with the file's full content. F2 includes only new/changed
  files as blocks; the tree block always lists the full new tree.

    python scripts/folderplan_pilot.py [--seed 20261211] [--out data/folderplan_pilot.jsonl]
"""

from __future__ import annotations

import argparse
import ast
import copy
import json
import os
import random
import re
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.validate_v8 import normalize, parse_messages  # noqa: E402

TEST_TIMEOUT_S = 10
MAX_FILE_LINES = 60

# --------------------------------------------------------------------------
# Vocabulary pools (no digits anywhere: keeps prompts/answers digit-clean
# except for intended numeric constants in code bodies).
# --------------------------------------------------------------------------

LAYER_ORDER = ["core", "data", "util", "textkit", "mathkit", "io_kit",
               "records", "helpers", "services", "engine", "tools", "reports"]
STEM_POOL = ["calc", "text_tools", "labels", "totals", "names", "checks",
             "formatter", "counts", "scoring", "lookup", "summary", "pricing",
             "records", "cleaning", "measures", "values", "words", "figures",
             "details", "groups"]
FOLDER_TOPICS = {
    "core": "core calculations", "data": "data handling", "util": "small utilities",
    "textkit": "text handling", "mathkit": "numeric helpers",
    "io_kit": "input and output helpers", "records": "record handling",
    "helpers": "general helpers", "services": "service logic",
    "engine": "engine logic", "tools": "tool helpers", "reports": "reporting helpers",
}
NUM_PARAMS = ["amount", "value", "number", "score", "total", "size"]
STR_PARAMS = ["text", "label", "name", "word", "phrase"]
PHRASES = ["Harbor Light", "cedar box", "NORTH wind", "one two three",
           "a bb ccc dddd eeeee", "  padded  text  ", "Willow Creek", "single",
           "red fox runs", "UPPER lower MiXeD", "extraordinary length matters", ""]
PRODUCTS = [
    "an inventory tracker for small warehouses",
    "a library loan helper for local libraries",
    "a study flashcard organizer for students",
    "a billing receipt helper for freelancers",
    "a garden planting planner for hobby growers",
    "a club event roster tool for community groups",
    "a recipe collection binder for home cooks",
    "a reading list keeper for book clubs",
]
NAME_PARTS = {
    "num": (["scale", "boost", "grow", "raise", "lift", "expand", "stretch", "amplify"],
            ["_value", "_total", "_amount", "_score", "_number", "_result"]),
    "num2": (["add", "combine", "merge", "join", "sum", "pair"],
             ["_pair", "_values", "_total", "_amounts", "_numbers", "_items"]),
    "str": (["clean", "tidy", "normalize", "format", "polish", "trim", "shape"],
            ["_label", "_text", "_name", "_title", "_word", "_phrase"]),
    "count": (["count", "tally", "measure", "track"],
              ["_words", "_long_words", "_items", "_tokens", "_terms"]),
}
DOCS = {
    "num": ["Return the adjusted value.", "Compute the new value.", "Produce the scaled value."],
    "num2": ["Combine the two inputs.", "Return the combined value.", "Merge the two inputs."],
    "str": ["Return the cleaned text.", "Format the text.", "Return the shaped text."],
    "count": ["Return how many items were found.", "Count the matching items.", "Measure the text."],
}


def _rank(folder: str) -> int:
    return LAYER_ORDER.index(folder)


def _pick_name(rng: random.Random, kind: str, used: set[str]) -> str:
    prefixes, suffixes = NAME_PARTS[kind]
    for _ in range(80):
        name = rng.choice(prefixes) + rng.choice(suffixes)
        if name not in used:
            used.add(name)
            return name
    raise RuntimeError("function-name pool exhausted")


def _doc(rng: random.Random, kind: str) -> str:
    return rng.choice(DOCS[kind])


# --------------------------------------------------------------------------
# Spec objects
# --------------------------------------------------------------------------

@dataclass
class Importable:
    dotted: str          # e.g. "core.calc"
    func: str
    kind: str            # num | num2 | str | count
    fn: object           # semantics callable (generator-side expected values)
    rank: int


@dataclass
class FuncSpec:
    name: str
    kind: str
    arity: int
    params: str
    desc: str
    block: list[str]                     # fully formatted source lines
    fn: object                           # semantics callable
    source: Importable | None = None     # imported entry this func builds on


@dataclass
class ModuleSpec:
    folder: str
    stem: str
    imports: list[tuple[str, str]]       # (dotted module, function name), sorted
    funcs: list[FuncSpec]
    doc: str


def module_path(mod: ModuleSpec) -> str:
    return f"{mod.folder}/{mod.stem}.py"


def module_dotted(mod: ModuleSpec) -> str:
    return f"{mod.folder}.{mod.stem}"


def _mk(name, params, doc, bodies, fn, kind, arity, desc, source=None) -> FuncSpec:
    block = [f"def {name}({params}):", f'    """{doc}"""']
    block += [f"    {b}" for b in bodies]
    return FuncSpec(name=name, kind=kind, arity=arity, params=params,
                    desc=desc, block=block, fn=fn, source=source)


# --- base (no-import) function builders: each returns a FuncSpec ----------

def _b_num_scale(rng, used):
    name = _pick_name(rng, "num", used); k = rng.randint(2, 9); p = rng.choice(NUM_PARAMS)
    return _mk(name, p, _doc(rng, "num"), [f"return {p} * {k}"],
               (lambda x, k=k: x * k), "num", 1, f"return `{p}` multiplied by {k}")


def _b_num_square(rng, used):
    name = _pick_name(rng, "num", used); p = rng.choice(NUM_PARAMS)
    return _mk(name, p, _doc(rng, "num"), [f"return {p} * {p}"],
               (lambda x: x * x), "num", 1, f"return `{p}` multiplied by itself")


def _b_num_add_const(rng, used):
    name = _pick_name(rng, "num", used); k = rng.randint(1, 9); p = rng.choice(NUM_PARAMS)
    return _mk(name, p, _doc(rng, "num"), [f"return {p} + {k}"],
               (lambda x, k=k: x + k), "num", 1, f"return `{p}` plus {k}")


def _b_num2_add(rng, used):
    name = _pick_name(rng, "num2", used); a, b = rng.sample(NUM_PARAMS, 2)
    return _mk(name, f"{a}, {b}", _doc(rng, "num2"), [f"return {a} + {b}"],
               (lambda x, y: x + y), "num2", 2, f"return `{a}` plus `{b}`")


def _b_num2_mul_sub(rng, used):
    name = _pick_name(rng, "num2", used); a, b = rng.sample(NUM_PARAMS, 2); k = rng.randint(1, 9)
    return _mk(name, f"{a}, {b}", _doc(rng, "num2"), [f"return {a} * {b} - {k}"],
               (lambda x, y, k=k: x * y - k), "num2", 2,
               f"return (`{a}` multiplied by `{b}`) minus {k}")


def _b_str_normalize(rng, used):
    name = _pick_name(rng, "str", used); t = rng.choice(STR_PARAMS)
    return _mk(name, t, _doc(rng, "str"), [f"return {t}.strip().lower()"],
               (lambda s: s.strip().lower()), "str", 1,
               f"return `{t}` with surrounding whitespace removed and all letters lowercased")


def _b_str_shout(rng, used):
    name = _pick_name(rng, "str", used); t = rng.choice(STR_PARAMS)
    punct = rng.choice(["!", "!!", "."])
    return _mk(name, t, _doc(rng, "str"), [f"return {t}.upper() + {punct!r}"],
               (lambda s, p=punct: s.upper() + p), "str", 1,
               f"return `{t}` in upper case followed by {punct!r}")


def _b_str_title(rng, used):
    name = _pick_name(rng, "str", used); t = rng.choice(STR_PARAMS)
    return _mk(name, t, _doc(rng, "str"), [f"return {t}.title()"],
               (lambda s: s.title()), "str", 1,
               f"return `{t}` in title case (first letter of each word upper case, the rest lower case)")


def _b_count_words(rng, used):
    name = _pick_name(rng, "count", used); t = rng.choice(STR_PARAMS)
    return _mk(name, t, _doc(rng, "count"),
               [f"return len({t}.split()) if {t}.strip() else 0"],
               (lambda s: len(s.split()) if s.strip() else 0), "count", 1,
               f"return the number of whitespace-separated words in `{t}` (zero for empty or whitespace-only text)")


def _b_count_long(rng, used):
    name = _pick_name(rng, "count", used); t = rng.choice(STR_PARAMS); k = rng.randint(3, 6)
    return _mk(name, t, _doc(rng, "count"),
               [f"return sum(1 for w in {t}.split() if len(w) > {k})"],
               (lambda s, k=k: sum(1 for w in s.split() if len(w) > k)), "count", 1,
               f"return how many words in `{t}` are longer than {k} characters")


BASE_BUILDERS = [_b_num_scale, _b_num_square, _b_num_add_const, _b_num2_add,
                 _b_num2_mul_sub, _b_str_normalize, _b_str_shout, _b_str_title,
                 _b_count_words, _b_count_long]

# --- composed builders: build on one imported entry ------------------------

def _c_num_mul(rng, used, e: Importable):
    name = _pick_name(rng, "num", used); p = rng.choice(NUM_PARAMS); k = rng.randint(2, 9)
    return _mk(name, p, _doc(rng, "num"), [f"return {e.func}({p}) * {k}"],
               (lambda x, g=e.fn, k=k: g(x) * k), "num", 1,
               f"return `{e.func}({p})` multiplied by {k}", source=e)


def _c_num_plus(rng, used, e: Importable):
    name = _pick_name(rng, "num", used); p = rng.choice(NUM_PARAMS); k = rng.randint(1, 9)
    return _mk(name, f"{p}, extra={k}", _doc(rng, "num"),
               [f"return {e.func}({p}) + extra"],
               (lambda x, extra=k, g=e.fn: g(x) + extra), "num", 1,
               f"return `{e.func}({p})` plus `extra` (which defaults to {k})", source=e)


def _c_num2_sub(rng, used, e: Importable):
    name = _pick_name(rng, "num2", used); a, b = rng.sample(NUM_PARAMS, 2); k = rng.randint(1, 9)
    return _mk(name, f"{a}, {b}", _doc(rng, "num2"), [f"return {e.func}({a}, {b}) - {k}"],
               (lambda x, y, g=e.fn, k=k: g(x, y) - k), "num2", 2,
               f"return `{e.func}({a}, {b})` minus {k}", source=e)


def _c_str_suffix(rng, used, e: Importable):
    name = _pick_name(rng, "str", used); t = rng.choice(STR_PARAMS)
    sfx = rng.choice(["!", "?", "...", " (ok)"])
    return _mk(name, t, _doc(rng, "str"), [f"return {e.func}({t}) + {sfx!r}"],
               (lambda s, g=e.fn, sfx=sfx: g(s) + sfx), "str", 1,
               f"return `{e.func}({t})` followed by {sfx!r}", source=e)


def _c_str_upper(rng, used, e: Importable):
    name = _pick_name(rng, "str", used); t = rng.choice(STR_PARAMS)
    return _mk(name, t, _doc(rng, "str"), [f"return {e.func}({t}).upper()"],
               (lambda s, g=e.fn: g(s).upper()), "str", 1,
               f"return `{e.func}({t})` converted to upper case", source=e)


def _c_count_mul(rng, used, e: Importable):
    name = _pick_name(rng, "count", used); t = rng.choice(STR_PARAMS); k = rng.randint(2, 5)
    return _mk(name, t, _doc(rng, "count"), [f"return {e.func}({t}) * {k}"],
               (lambda s, g=e.fn, k=k: g(s) * k), "count", 1,
               f"return `{e.func}({t})` multiplied by {k}", source=e)


def _c_count_plus(rng, used, e: Importable):
    name = _pick_name(rng, "count", used); t = rng.choice(STR_PARAMS); k = rng.randint(1, 9)
    return _mk(name, t, _doc(rng, "count"), [f"return {e.func}({t}) + {k}"],
               (lambda s, g=e.fn, k=k: g(s) + k), "count", 1,
               f"return `{e.func}({t})` plus {k}", source=e)


COMPOSED = {
    "num": [_c_num_mul, _c_num_plus],
    "num2": [_c_num2_sub],
    "str": [_c_str_suffix, _c_str_upper],
    "count": [_c_count_mul, _c_count_plus],
}


def _make_func(rng: random.Random, used_names: set[str],
               registry: list[Importable], allow_composed: bool) -> FuncSpec:
    if allow_composed and registry and rng.random() < 0.55:
        entry = rng.choice(registry)
        return rng.choice(COMPOSED[entry.kind])(rng, used_names, entry)
    return rng.choice(BASE_BUILDERS)(rng, used_names)


def _module_doc(rng: random.Random, folder: str) -> str:
    style = rng.choice(["Helpers for {t}.", "Utilities for {t}.", "Small helpers for {t}."])
    return style.format(t=FOLDER_TOPICS[folder])


def build_base_spec(rng: random.Random) -> list[ModuleSpec]:
    """Ground-truth tree: 2-4 folders, 3-7 modules, imports only downward
    (a module may import only from strictly lower-ranked folders)."""
    n_folders = rng.randint(2, 4)
    folders = sorted(rng.sample(LAYER_ORDER, n_folders), key=LAYER_ORDER.index)
    n_files = rng.randint(max(3, n_folders), 7)
    counts = {f: 1 for f in folders}
    for _ in range(n_files - n_folders):
        counts[rng.choice(folders)] += 1
    plan: list[tuple[str, str]] = []
    for f in folders:
        for stem in rng.sample(STEM_POOL, counts[f]):
            plan.append((f, stem))
    rng.shuffle(plan)
    plan.sort(key=lambda x: _rank(x[0]))  # stable: rank order, shuffled within rank

    registry: list[Importable] = []
    used_names: set[str] = set()
    modules: list[ModuleSpec] = []
    for folder, stem in plan:
        rank = _rank(folder)
        funcs: list[FuncSpec] = []
        imports: set[tuple[str, str]] = set()
        for _ in range(rng.choice([1, 1, 2, 2])):
            fs = _make_func(rng, used_names, registry, allow_composed=rank > 0)
            funcs.append(fs)
            if fs.source is not None:
                imports.add((fs.source.dotted, fs.source.func))
        mod = ModuleSpec(folder=folder, stem=stem, imports=sorted(imports),
                         funcs=funcs, doc=_module_doc(rng, folder))
        modules.append(mod)
        for fs in funcs:
            registry.append(Importable(dotted=module_dotted(mod), func=fs.name,
                                       kind=fs.kind, fn=fs.fn, rank=rank))
    return modules


def render_module(mod: ModuleSpec) -> str:
    lines = [f'"""{mod.doc}"""', ""]
    for dotted, fn in mod.imports:
        lines.append(f"from {dotted} import {fn}")
    if mod.imports:
        lines.append("")
    blocks = ["\n".join(fs.block) for fs in mod.funcs]
    lines.append("\n\n\n".join(blocks))
    content = "\n".join(lines).rstrip() + "\n"
    assert len(content.splitlines()) <= MAX_FILE_LINES, "generated file too long"
    return content


def render_files(modules: list[ModuleSpec]) -> dict[str, str]:
    return {module_path(m): render_module(m) for m in modules}


def _sample_args(rng: random.Random, fs: FuncSpec) -> tuple:
    if fs.kind == "num2":
        return (rng.randint(2, 12), rng.randint(3, 15))
    if fs.kind == "num":
        return (rng.randint(2, 18),)
    return (rng.choice(PHRASES),)


def render_tests(modules: list[ModuleSpec], rng: random.Random) -> str:
    lines = ["import sys", "from pathlib import Path", "",
             'sys.path.insert(0, str(Path(__file__).resolve().parent))', ""]
    for mod in sorted(modules, key=module_path):
        names = ", ".join(fs.name for fs in mod.funcs)
        lines.append(f"from {module_dotted(mod)} import {names}")
    lines += ["", ""]
    test_names = []
    for mod in sorted(modules, key=module_path):
        for fs in mod.funcs:
            test_names.append(f"test_{fs.name}")
            lines.append(f"def test_{fs.name}():")
            for _ in range(rng.choice([2, 2, 3])):
                args = _sample_args(rng, fs)
                expected = fs.fn(*args)
                arg_text = ", ".join(repr(a) for a in args)
                lines.append(f"    assert {fs.name}({arg_text}) == {expected!r}")
            lines += ["", ""]
    lines.append('if __name__ == "__main__":')
    for tn in test_names:
        lines.append(f"    {tn}()")
    lines.append('    print("folderplan spec tests passed")')
    return "\n".join(lines) + "\n"


def _dep_order(modules: list[ModuleSpec]) -> list[ModuleSpec]:
    return sorted(modules, key=lambda m: (_rank(m.folder), module_path(m)))


# --------------------------------------------------------------------------
# Prompt / answer rendering (exact parseable format)
# --------------------------------------------------------------------------

def _tree_block(paths) -> str:
    return "```tree\n" + "\n".join(sorted(paths)) + "\n```"


def _file_block(path: str, content: str) -> str:
    return f"### {path}\n```python\n{content.rstrip()}\n```"


def render_f1_answer(modules: list[ModuleSpec]) -> str:
    parts = [_tree_block([module_path(m) for m in modules])]
    for mod in _dep_order(modules):
        parts.append(_file_block(module_path(mod), render_module(mod)))
    return "\n\n".join(parts)


def render_f1_prompt(modules: list[ModuleSpec], rng: random.Random) -> str:
    project = rng.choice(["harbor", "willow", "cedar", "stone", "copper", "north", "alder", "maple"]) \
        + rng.choice(["ly", "box", "kit", "wise", "post", "line"])
    lines = [f"Build a small Python project called `{project}`: {rng.choice(PRODUCTS)}.", "",
             "Create exactly these files (relative paths):"]
    for p in sorted(module_path(m) for m in modules):
        lines.append(f"- {p}")
    lines += ["", "Requirements per file:"]
    for mod in sorted(modules, key=module_path):
        lines.append(f"- `{module_path(mod)}`:")
        for fs in mod.funcs:
            lines.append(f"  - `{fs.name}({fs.params})` — {fs.desc}.")
        if mod.imports:
            allowed = ", ".join(f"`{fn}` from `{d.replace('.', '/')}.py`" for d, fn in mod.imports)
            lines.append(f"  - It may import only: {allowed}. Do not import anything else.")
        else:
            lines.append("  - It must not import any project files.")
    lines += ["",
              "Reply with a ```tree block listing every relative path first, then for each "
              "file a heading line `### <relative/path.py>` immediately followed by a fenced "
              "python block with the file's full content. Reply with nothing else."]
    return "\n".join(lines)


def build_f1_spec(rng: random.Random) -> dict:
    modules = build_base_spec(rng)
    return {"modules": modules, "files": render_files(modules),
            "paths": sorted(module_path(m) for m in modules),
            "test_code": render_tests(modules, rng)}


# --------------------------------------------------------------------------
# F2 edits
# --------------------------------------------------------------------------

def _importers_of(modules: list[ModuleSpec], dotted: str) -> list[ModuleSpec]:
    return [m for m in modules if any(d == dotted for d, _fn in m.imports)]


def _sources_of(modules: list[ModuleSpec], dotted: str) -> list[ModuleSpec]:
    by_dotted = {module_dotted(m): m for m in modules}
    out = []
    for m in modules:
        if module_dotted(m) == dotted:
            for d, _fn in m.imports:
                if d in by_dotted:
                    out.append(by_dotted[d])
    return out


def _retarget_imports(modules: list[ModuleSpec], old_dotted: str, new_dotted: str) -> None:
    for mod in modules:
        mod.imports = sorted({(new_dotted if d == old_dotted else d, fn)
                              for d, fn in mod.imports})


def _apply_move(rng, base):
    modules = copy.deepcopy(base)
    folders = sorted({m.folder for m in modules}, key=_rank)
    candidates = []
    for m in modules:
        dotted = module_dotted(m)
        lo = max((_rank(s.folder) for s in _sources_of(modules, dotted)), default=-1)
        hi = min((_rank(i.folder) for i in _importers_of(modules, dotted)), default=len(LAYER_ORDER))
        for f in folders:
            if f == m.folder or not (lo < _rank(f) < hi):
                continue
            if any(x.folder == f and x.stem == m.stem for x in modules):
                continue
            candidates.append((m, f))
    if not candidates:
        return None
    mod, new_folder = rng.choice(candidates)
    old_path, old_dotted = module_path(mod), module_dotted(mod)
    mod.folder = new_folder
    _retarget_imports(modules, old_dotted, module_dotted(mod))
    request = (f"Move `{old_path}` into the `{new_folder}/` folder (same file name `{mod.stem}.py`), "
               "and update every import that references it. No other file may change.")
    return modules, request


def _apply_rename(rng, base):
    modules = copy.deepcopy(base)
    mod = rng.choice(modules)
    used_stems = {m.stem for m in modules if m.folder == mod.folder}
    options = [s for s in STEM_POOL if s not in used_stems]
    if not options:
        return None
    old_path, old_dotted = module_path(mod), module_dotted(mod)
    mod.stem = rng.choice(options)
    _retarget_imports(modules, old_dotted, module_dotted(mod))
    request = (f"Rename `{old_path}` to `{module_path(mod)}` and update every import "
               "that references it. No other file may change.")
    return modules, request


def _apply_add(rng, base):
    modules = copy.deepcopy(base)
    folders = sorted({m.folder for m in modules}, key=_rank)
    pairs = [(f, h) for f in folders for h in modules if _rank(h.folder) > _rank(f)]
    if not pairs:
        return None
    new_folder, host = rng.choice(pairs)
    used_stems = {m.stem for m in modules if m.folder == new_folder}
    options = [s for s in STEM_POOL if s not in used_stems]
    if not options:
        return None
    new_stem = rng.choice(options)
    used_names = {fs.name for m in modules for fs in m.funcs}
    registry = [Importable(module_dotted(m), fs.name, fs.kind, fs.fn, _rank(m.folder))
                for m in modules if _rank(m.folder) < _rank(new_folder) for fs in m.funcs]
    new_func = _make_func(rng, used_names, registry,
                          allow_composed=_rank(new_folder) > 0 and bool(registry))
    new_imports = [(new_func.source.dotted, new_func.source.func)] if new_func.source else []
    new_mod = ModuleSpec(folder=new_folder, stem=new_stem, imports=sorted(new_imports),
                         funcs=[new_func], doc=_module_doc(rng, new_folder))
    modules.append(new_mod)
    entry = Importable(module_dotted(new_mod), new_func.name, new_func.kind,
                       new_func.fn, _rank(new_folder))
    host_func = rng.choice(COMPOSED[entry.kind])(rng, used_names, entry)
    host.funcs.append(host_func)
    host.imports = sorted(set(host.imports) | {(entry.dotted, entry.func)})
    request = (f"Add a new file `{module_path(new_mod)}` defining "
               f"`{new_func.name}({new_func.params})` which must {new_func.desc}. "
               f"Then update `{module_path(host)}` by adding "
               f"`{host_func.name}({host_func.params})` which must {host_func.desc}; "
               f"`{module_path(host)}` may import `{new_func.name}` from `{module_path(new_mod)}`. "
               "No other file may change.")
    return modules, request


EDITORS = [_apply_move, _apply_rename, _apply_add]


def build_f2_spec(rng: random.Random) -> dict | None:
    for _ in range(12):
        base = build_base_spec(rng)
        applied = rng.choice(EDITORS)(rng, base)
        if applied is None:
            continue
        new_modules, request = applied
        original_files = render_files(base)
        new_files = render_files(new_modules)
        scope = {p for p in new_files if p not in original_files or new_files[p] != original_files[p]}
        removed = {p for p in original_files if p not in new_files}
        if not scope:
            continue
        return {"modules": new_modules, "original_files": original_files,
                "new_files": new_files, "scope": scope, "removed": removed,
                "request": request,
                "paths": sorted(new_files),
                "test_code": render_tests(new_modules, rng)}
    return None


def render_f2_prompt(spec: dict) -> str:
    parts = ["Here is a small Python project in its current state.", "",
             _tree_block(sorted(spec["original_files"])), ""]
    for p in sorted(spec["original_files"]):
        parts.append(_file_block(p, spec["original_files"][p]))
        parts.append("")
    parts.append(f"Edit request: {spec['request']}")
    parts.append("")
    parts.append("Reply with a ```tree block listing the NEW full set of relative paths first, "
                 "then a heading line `### <relative/path.py>` immediately followed by a fenced "
                 "python block for each new or changed file only (full new content). "
                 "Do not include unchanged files. Reply with nothing else.")
    return "\n".join(parts)


def render_f2_answer(spec: dict) -> str:
    parts = [_tree_block(sorted(spec["new_files"]))]
    for p in sorted(spec["scope"]):
        parts.append(_file_block(p, spec["new_files"][p]))
    return "\n\n".join(parts)


# --------------------------------------------------------------------------
# Independent verifier (re-parses the ANSWER text; never trusts generator state)
# --------------------------------------------------------------------------

_PATH_RE = re.compile(r"^[a-z][a-z0-9_]*(/[a-z][a-z0-9_]*)+\.py$")
_HEADING_RE = re.compile(r"^### (\S+)$")


def parse_answer(answer: str) -> tuple[list[str], dict[str, str]]:
    """Strictly parse the required format. Raises ValueError on any deviation."""
    lines = answer.strip().splitlines()
    if not lines or lines[0].strip() != "```tree":
        raise ValueError("answer must start with a ```tree block")
    tree: list[str] = []
    i = 1
    while i < len(lines) and lines[i].strip() != "```":
        p = lines[i].strip()
        if p:
            if not _PATH_RE.match(p):
                raise ValueError(f"bad tree path: {p!r}")
            tree.append(p)
        i += 1
    if i >= len(lines):
        raise ValueError("unterminated tree block")
    if not tree or len(set(tree)) != len(tree):
        raise ValueError("tree block empty or has duplicate paths")
    i += 1
    files: dict[str, str] = {}
    while i < len(lines):
        if not lines[i].strip():
            i += 1
            continue
        m = _HEADING_RE.match(lines[i].strip())
        if not m:
            raise ValueError(f"expected ### heading, got: {lines[i]!r}")
        path = m.group(1)
        if not _PATH_RE.match(path):
            raise ValueError(f"bad file path: {path!r}")
        if path in files:
            raise ValueError(f"duplicate file block: {path}")
        i += 1
        if i >= len(lines) or lines[i].strip() != "```python":
            raise ValueError(f"heading {path} not immediately followed by ```python")
        i += 1
        body: list[str] = []
        while i < len(lines) and lines[i].strip() != "```":
            body.append(lines[i])
            i += 1
        if i >= len(lines):
            raise ValueError(f"unterminated code block for {path}")
        i += 1
        files[path] = "\n".join(body) + "\n"
    return tree, files


def _check_imports(files: dict[str, str]) -> str | None:
    """Resolve project imports; detect cycles. Returns a reason or None."""
    dotted_to_path = {p[:-3].replace("/", "."): p for p in files}
    graph: dict[str, set[str]] = {}
    for path, content in files.items():
        dotted = path[:-3].replace("/", ".")
        deps: set[str] = set()
        tree_ast = ast.parse(content)
        for node in ast.walk(tree_ast):
            mods = []
            if isinstance(node, ast.ImportFrom):
                if node.level:
                    return f"relative_import:{path}"
                if node.module:
                    mods = [node.module]
            elif isinstance(node, ast.Import):
                mods = [a.name for a in node.names]
            for mname in mods:
                top = mname.split(".")[0]
                # Only project imports matter; generated code imports nothing else.
                if any(p.startswith(top + "/") for p in files) or mname in dotted_to_path:
                    if mname not in dotted_to_path:
                        return f"unresolved_import:{mname} in {path}"
                    deps.add(mname)
        graph[dotted] = deps
    WHITE, GREY, BLACK = 0, 1, 2
    color = {d: WHITE for d in graph}

    def visit(d: str) -> bool:  # True = cycle found
        color[d] = GREY
        for dep in sorted(graph[d]):
            if color[dep] == GREY:
                return True
            if color[dep] == WHITE and visit(dep):
                return True
        color[d] = BLACK
        return False

    for d in sorted(graph):
        if color[d] == WHITE and visit(d):
            return "circular_import"
    return None


def _run_spec_tests(tmp: Path, test_code: str) -> tuple[bool, str]:
    (tmp / "folderplan_spec_tests.py").write_text(test_code, encoding="utf-8", newline="\n")
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONNOUSERSITE"] = "1"
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-B", "folderplan_spec_tests.py"],
            cwd=str(tmp), capture_output=True, text=True,
            timeout=TEST_TIMEOUT_S, env=env)
    except subprocess.TimeoutExpired:
        return False, "spec_tests_timeout"
    except OSError:
        return False, "spec_tests_os_error"
    if proc.returncode != 0:
        return False, "spec_tests_failed"
    return True, "ok"


def _verify_files(files: dict[str, str], expected_paths, test_code: str) -> tuple[bool, str]:
    if set(files) != set(expected_paths):
        return False, "tree_path_mismatch"
    for path in sorted(files):
        try:
            compile(files[path], path, "exec")
        except SyntaxError:
            return False, f"compile_error:{path}"
    bad = _check_imports(files)
    if bad:
        return False, bad
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        for path, content in files.items():
            dest = tmp / path
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(content, encoding="utf-8", newline="\n")
        return _run_spec_tests(tmp, test_code)


def verify_f1(answer: str, expected_paths, test_code: str) -> tuple[bool, str]:
    try:
        tree, files = parse_answer(answer)
    except ValueError:
        return False, "unparseable_answer"
    if set(files) != set(tree):
        return False, "tree_files_mismatch"
    return _verify_files(files, expected_paths, test_code)


def verify_f2(answer: str, original_files: dict[str, str], expected_paths,
              scope_paths, removed_paths, test_code: str) -> tuple[bool, str]:
    try:
        tree, files = parse_answer(answer)
    except ValueError:
        return False, "unparseable_answer"
    if set(tree) != set(expected_paths):
        return False, "tree_path_mismatch"
    if set(files) != set(scope_paths):
        return False, "diff_scope_mismatch"
    applied = dict(original_files)
    for p in removed_paths:
        applied.pop(p, None)
    applied.update(files)
    for path, content in original_files.items():
        if path in scope_paths or path in removed_paths:
            continue
        if applied.get(path) != content:
            return False, f"untouched_file_changed:{path}"
    return _verify_files(applied, expected_paths, test_code)


# --------------------------------------------------------------------------
# Row generation with stats
# --------------------------------------------------------------------------

def _row(prompt: str, answer: str, kind: str) -> dict:
    text = (
        f"<|im_start|>user\n{prompt}<|im_end|>\n"
        f"<|im_start|>assistant\n<think>\n\n</think>\n\n{answer}<|im_end|>"
    )
    return {"text": text, "section": "general", "slice": "folderplan",
            "source": "folderplan-programmatic-v1", "license": "original", "kind": kind}


def _reason(stats: dict, reason: str) -> None:
    stats["reasons"][reason] = stats["reasons"].get(reason, 0) + 1


def _attempt_f1(rng: random.Random, stats: dict):
    spec = build_f1_spec(rng)
    answer = render_f1_answer(spec["modules"])
    prompt = render_f1_prompt(spec["modules"], rng)
    try:
        parse_answer(answer)
    except ValueError:
        stats["ambiguous"] += 1
        return None, "ambiguous_unparseable"
    ok, reason = verify_f1(answer, spec["paths"], spec["test_code"])
    if not ok:
        return None, reason
    return _row(prompt, answer, "folderplan_f1"), "ok"


def _attempt_f2(rng: random.Random, stats: dict):
    spec = build_f2_spec(rng)
    if spec is None:
        return None, "f2_infeasible"
    answer = render_f2_answer(spec)
    prompt = render_f2_prompt(spec)
    try:
        parse_answer(answer)
    except ValueError:
        stats["ambiguous"] += 1
        return None, "ambiguous_unparseable"
    ok, reason = verify_f2(answer, spec["original_files"], spec["paths"],
                           spec["scope"], spec["removed"], spec["test_code"])
    if not ok:
        return None, reason
    return _row(prompt, answer, "folderplan_f2"), "ok"


def make_rows_with_stats(seed: int = 20261211, n_f1: int = 240, n_f2: int = 160):
    rng = random.Random(seed)
    rows: list[dict] = []
    stats = {
        "f1": {"attempts": n_f1, "kept": 0, "reasons": {}},
        "f2": {"attempts": n_f2, "kept": 0, "reasons": {}},
        "ambiguous": 0,
    }
    for family, count, attempt in (("f1", n_f1, _attempt_f1), ("f2", n_f2, _attempt_f2)):
        fam = stats[family]
        for _ in range(count):
            try:
                row, reason = attempt(rng, stats)
            except Exception as exc:  # generator bug on this attempt: count it, keep going
                row, reason = None, f"generator_error:{type(exc).__name__}"
            if row is None:
                _reason(fam, reason)
            else:
                fam["kept"] += 1
                rows.append(row)
    rng.shuffle(rows)
    return rows, stats


def make_rows(seed: int = 20261211, n_f1: int = 240, n_f2: int = 160) -> list[dict]:
    rows, _stats = make_rows_with_stats(seed=seed, n_f1=n_f1, n_f2=n_f2)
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
    ap.add_argument("--seed", type=int, default=20261211)
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "folderplan_pilot.jsonl")
    ap.add_argument("--f1-count", type=int, default=240)
    ap.add_argument("--f2-count", type=int, default=160)
    args = ap.parse_args(argv)

    started = time.perf_counter()
    rows, stats = make_rows_with_stats(seed=args.seed, n_f1=args.f1_count, n_f2=args.f2_count)
    gen_seconds = time.perf_counter() - started

    seen = load_seen(ROOT / "data" / "final_tier22")
    kept, own = [], set()
    collisions_tier22 = 0
    collisions_own = 0
    for row in rows:
        key = normalize(parse_messages(row["text"])[0][1])
        if key in seen:
            collisions_tier22 += 1
            continue
        if key in own:
            collisions_own += 1
            continue
        own.add(key)
        kept.append(row)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8", newline="\n") as handle:
        for row in kept:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")

    f1, f2 = stats["f1"], stats["f2"]
    print(f"seed={args.seed} runtime_s={gen_seconds:.1f}")
    print(f"f1 attempts={f1['attempts']} verified_kept={f1['kept']} rejected={f1['attempts'] - f1['kept']} reasons={f1['reasons']}")
    print(f"f2 attempts={f2['attempts']} verified_kept={f2['kept']} rejected={f2['attempts'] - f2['kept']} reasons={f2['reasons']}")
    attempts = f1["attempts"] + f2["attempts"]
    verified = f1["kept"] + f2["kept"]
    yield_pct = 100.0 * verified / attempts if attempts else 0.0
    print(f"total attempts={attempts} verified={verified} yield_pct={yield_pct:.1f} ambiguous={stats['ambiguous']}")
    print(f"contamination collisions tier22={collisions_tier22} own_duplicates={collisions_own}")
    print(f"final kept={len(kept)} wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
