#!/usr/bin/env python3
"""Code v3: harder execution-verified tasks from Nanbeige (local server).

Graph traversals, interval merging, two-sum, subsequence and encoding
tasks with reference implementations in this script. Candidate code is
executed against reference-computed tests in a subprocess; imports are
allowlisted (collections/heapq/math/bisect only). Rows stamped
source=nanbeige-code-v3.

    python scripts/teacher_code_v3.py [--seed 29]
Server must be running externally (llama-server, port 18080).
"""

from __future__ import annotations

import argparse
import json
import random
import re
import subprocess
import sys
import tempfile
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import teacher_pilot as V1  # noqa: E402
from scripts.validate_v8 import normalize, parse_messages  # noqa: E402

NODES = ["A", "B", "C", "D", "E", "F"]


def _rand_graph(rng: random.Random) -> dict:
    nodes = rng.sample(NODES, rng.randint(4, 6))
    graph = {n: [] for n in nodes}
    for a in nodes:
        for b in nodes:
            if a != b and rng.random() < 0.35:
                graph[a].append(b)
    for n in nodes:
        rng.shuffle(graph[n])
    return graph


def _bfs_levels(graph: dict, start: str) -> dict:
    levels = {start: 0}
    queue = deque([start])
    while queue:
        node = queue.popleft()
        for nb in graph.get(node, []):
            if nb not in levels:
                levels[nb] = levels[node] + 1
                queue.append(nb)
    return levels


def _dfs_order(graph: dict, start: str) -> list:
    order, visited = [], set()

    def visit(node):
        visited.add(node)
        order.append(node)
        for nb in graph.get(node, []):
            if nb not in visited:
                visit(nb)

    visit(start)
    return order


def _topo(graph: dict) -> list:
    remaining = {n: set(graph.get(n, [])) for n in graph}
    result = []
    placed = set()
    while len(result) < len(graph):
        ready = sorted(n for n in graph if n not in placed
                       and remaining[n] <= placed)
        if not ready:
            break
        nxt = ready[0]
        result.append(nxt)
        placed.add(nxt)
    return result


def _lis_length(nums: list) -> int:
    best = [1] * len(nums)
    for i in range(len(nums)):
        for j in range(i):
            if nums[j] < nums[i]:
                best[i] = max(best[i], best[j] + 1)
    return max(best) if best else 0


def _merge_intervals(intervals: list) -> list:
    merged = []
    for start, end in sorted(intervals):
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return merged


def _two_sum(nums: list, target: int) -> list:
    for i in range(len(nums)):
        for j in range(i + 1, len(nums)):
            if nums[i] + nums[j] == target:
                return [i, j]
    return []


def _shortest_path(graph: dict, start: str, goal: str) -> list:
    queue = deque([[start]])
    seen = {start}
    while queue:
        path = queue.popleft()
        node = path[-1]
        if node == goal:
            return path
        for nb in graph.get(node, []):
            if nb not in seen:
                seen.add(nb)
                queue.append(path + [nb])
    return []


def _rle(s: str) -> list:
    out = []
    for ch in s:
        if out and out[-1][0] == ch:
            out[-1][1] += 1
        else:
            out.append([ch, 1])
    return out


def _group_anagrams_ref(words: list) -> dict:
    groups: dict = {}
    for w in words:
        key = tuple(sorted(w))
        groups.setdefault(key, []).append(w)
    return {"|".join(k): v for k, v in groups.items()}


def _bisect_left_ref(sorted_nums: list, target: int) -> int:
    lo, hi = 0, len(sorted_nums)
    while lo < hi:
        mid = (lo + hi) // 2
        if sorted_nums[mid] < target:
            lo = mid + 1
        else:
            hi = mid
    return lo


def _sum_nested(obj) -> int:
    if isinstance(obj, int):
        return obj
    if isinstance(obj, list):
        return sum(_sum_nested(x) for x in obj)
    if isinstance(obj, dict):
        return sum(_sum_nested(v) for v in obj.values())
    return 0


TEMPLATES = [
    ("bfs_levels", "bfs_levels(graph, start)",
     "return a dict mapping each node reachable from start to its BFS distance (start distance 0), exploring neighbors in listed order",
     _bfs_levels, lambda r: _bfs_args(r)),
    ("dfs_order", "dfs_order(graph, start)",
     "return the depth-first pre-order visit sequence from start, visiting neighbors in listed order and each node once",
     _dfs_order, lambda r: _dfs_args(r)),
    ("topo_sort", "topo_sort(graph)",
     "return a topological order of the DAG graph (edges node -> its prerequisites list is ignored; treat each listed neighbor as coming after the node is wrong: neighbors must come later), repeatedly choosing the alphabetically smallest available node whose predecessors are all placed",
     None, None),  # replaced below (spec needs care)
    ("lis_length", "lis_length(nums)",
     "return the length of the longest strictly increasing subsequence of nums",
     _lis_length, lambda r: ([r.randint(0, 15) for _ in range(r.randint(4, 9))],)),
    ("merge_intervals", "merge_intervals(intervals)",
     "return the intervals merged so overlapping or touching intervals are combined, sorted by start",
     _merge_intervals, lambda r: _intervals_args(r)),
    ("two_sum_indices", "two_sum_indices(nums, target)",
     "return [i, j] with i < j and nums[i] + nums[j] == target, choosing the smallest i then smallest j; return [] if none",
     _two_sum, lambda r: _two_sum_args(r)),
    ("shortest_path", "shortest_path(graph, start, goal)",
     "return a shortest unweighted path from start to goal as a list of nodes, exploring neighbors in listed order; return [] if unreachable",
     _shortest_path, lambda r: _path_args(r)),
    ("run_length_encode", "run_length_encode(text)",
     "return run-length encoding of text as a list of [character, count] pairs",
     _rle, lambda r: ("".join(r.choice("aaabbc") for _ in range(r.randint(4, 10))),)),
    ("group_anagrams", "group_anagrams_dict(words)",
     "return a dict keyed by the sorted letters of each word joined by '|' (e.g. 'aet' for 'eat'), mapping to the words in that group in input order",
     _group_anagrams_ref, lambda r: (r.choices(["eat", "tea", "tan", "ate", "nat", "bat"], k=r.randint(3, 6)),)),
    ("bisect_left_index", "bisect_left_index(sorted_nums, target)",
     "return the leftmost index at which target could be inserted into the ascending list sorted_nums to keep it sorted",
     _bisect_left_ref, lambda r: _bisect_args(r)),
    ("sum_nested_numbers", "sum_nested_numbers(obj)",
     "return the sum of all integers in obj, recursing into nested lists and dict values (ignore non-integers)",
     _sum_nested, lambda r: ([r.randint(1, 15), [r.randint(1, 15), {"k": r.randint(1, 15)}], r.randint(1, 15)],)),
]


def _bfs_args(rng: random.Random) -> tuple:
    graph = _rand_graph(rng)
    return (graph, rng.choice(list(graph)))


def _dfs_args(rng: random.Random) -> tuple:
    graph = _rand_graph(rng)
    return (graph, rng.choice(list(graph)))


def _topo_args(rng: random.Random) -> tuple:
    nodes = rng.sample(NODES, rng.randint(4, 6))
    order = nodes[:]
    rng.shuffle(order)
    graph = {n: [] for n in nodes}
    for i in range(len(order)):
        for j in range(i + 1, len(order)):
            if rng.random() < 0.4:
                graph[order[i]].append(order[j])
    return (graph,)


def _topo_ref(graph: dict) -> list:
    # graph[node] = nodes that must come AFTER node; repeatedly pick the
    # alphabetically smallest node whose predecessors are all placed.
    preds = {n: set() for n in graph}
    for node, afters in graph.items():
        for after in afters:
            if after in preds:
                preds[after].add(node)
    result, placed = [], set()
    while len(result) < len(graph):
        ready = sorted(n for n in graph if n not in placed and preds[n] <= placed)
        if not ready:
            break
        result.append(ready[0])
        placed.add(ready[0])
    return result


def _intervals_args(rng: random.Random) -> tuple:
    out = []
    for _ in range(rng.randint(3, 6)):
        a = rng.randint(0, 15)
        out.append([a, a + rng.randint(1, 6)])
    return (out,)


def _two_sum_args(rng: random.Random) -> tuple:
    nums = [rng.randint(1, 15) for _ in range(rng.randint(4, 8))]
    i, j = sorted(rng.sample(range(len(nums)), 2))
    return (nums, nums[i] + nums[j])


def _path_args(rng: random.Random) -> tuple:
    graph = _rand_graph(rng)
    nodes = list(graph)
    start, goal = rng.sample(nodes, 2)
    return (graph, start, goal)


def _bisect_args(rng: random.Random) -> tuple:
    nums = sorted(rng.choices(range(20), k=rng.randint(3, 7)))
    return (nums, rng.randint(0, 20))


# Fix topo template (defined after helpers for clarity)
TEMPLATES[2] = (
    "topo_sort", "topo_sort(graph)",
    "return a topological order of graph where graph[node] lists nodes that must come after node; repeatedly choose the alphabetically smallest node whose predecessors are all placed",
    _topo_ref, _topo_args,
)


def code_items_v3(rng: random.Random, variants_per_template: int = 4) -> list[dict]:
    items: list[dict] = []
    for name, sig, desc, ref, gen_args in TEMPLATES:
        for _ in range(variants_per_template):
            tests = []
            seen: set[str] = set()
            attempts = 0
            while len(tests) < 3 and attempts < 15:
                attempts += 1
                args = gen_args(rng)
                key = repr(args)
                if key in seen:
                    continue
                seen.add(key)
                try:
                    expected = ref(*args)
                except Exception:
                    continue
                if name == "topo_sort" and len(expected) != len(args[0]):
                    continue  # cyclic fixture; skip
                tests.append((args, expected))
            prompt = (
                f"Write a Python function with this signature: `{sig}`. "
                f"It should {desc}. Return the result; do not print anything. "
                f"Reply with only the Python code in a ```python block."
            )
            items.append({"kind": "code", "template": name, "prompt": prompt,
                          "function": name, "tests": tests})
    rng.shuffle(items)
    return items


def _extract_code(text: str, function: str) -> str | None:
    match = re.search(r"```(?:python)?\n(.*?)```", text or "", re.S)
    if match:
        return match.group(1).strip()
    idx = (text or "").find(f"def {function}")
    return (text or "")[idx:].strip() if idx >= 0 else None


_ALLOWED_IMPORT = re.compile(
    r"^(import (collections|heapq|math|bisect)\b|from (collections|heapq|math|bisect) import )",
    re.M,
)
_UNSAFE = re.compile(r"\b(os|sys|subprocess|socket|open|exec|eval|__|input|print)\b")


def check_code_v3(code: str, function: str, tests: list) -> tuple[bool, str]:
    for line in code.splitlines():
        stripped = line.strip()
        if (stripped.startswith("import ") or stripped.startswith("from ")) \
                and not _ALLOWED_IMPORT.match(stripped):
            return False, "disallowed import"
    if _UNSAFE.search(code):
        return False, "unsafe tokens"
    harness = code + "\n"
    for args, expected in tests:
        harness += f"assert {function}({', '.join(repr(a) for a in args)}) == {expected!r}\n"
    harness += "print('OK')\n"
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "candidate.py"
        path.write_text(harness, encoding="utf-8")
        try:
            proc = subprocess.run([sys.executable, str(path)], cwd=tmp,
                                  capture_output=True, text=True, timeout=10)
        except subprocess.TimeoutExpired:
            return False, "timeout"
    return (True, "ok") if proc.returncode == 0 else (False, "tests failed")


def verify(item: dict, output: str) -> tuple[bool, str, str]:
    code = _extract_code(output, item["function"])
    if code is None:
        return False, "no code", ""
    ok, reason = check_code_v3(code, item["function"], item["tests"])
    if not ok:
        return False, reason, ""
    return True, "ok", f"```python\n{code}\n```"


def build_row(item: dict, assistant_text: str) -> dict:
    text = (
        f"<|im_start|>user\n{item['prompt']}<|im_end|>\n"
        f"<|im_start|>assistant\n<think>\n\n</think>\n\n{assistant_text}<|im_end|>"
    )
    return {"text": text, "section": "general", "slice": "code",
            "source": "nanbeige-code-v3", "license": "original", "kind": "code"}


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
    ap.add_argument("--seed", type=int, default=29)
    ap.add_argument("--variants", type=int, default=4)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--base-url", default="http://127.0.0.1:18080")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "teacher_code_v3.jsonl")
    args = ap.parse_args(argv)

    rng = random.Random(args.seed)
    items = code_items_v3(rng, args.variants)
    items = [it for it in items if it["tests"]]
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
            totals[item["template"]] += 1
            reasons[reason] += 1
            if ok:
                kept_counts[item["template"]] += 1
                kept.append(build_row(item, text))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8", newline="\n") as handle:
        for row in kept:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    print(f"kept={len(kept)}/{len(items)} wrote {args.out}")
    for template in sorted(totals):
        print(f"  {template}: {kept_counts[template]}/{totals[template]}")
    print("reasons:", dict(reasons.most_common()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
