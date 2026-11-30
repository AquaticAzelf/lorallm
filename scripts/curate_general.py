"""Quality- and task-aware curation of the general SFT pool.

Reads the deduplicated rows produced by ``scripts/fetch_open_data.py`` and
writes a pinned 9,000-row training pool whose ``task_category`` uses exactly
the six canonical names required by the companion fine-tune.

Selection has three stages:

1. **Primary (measured quality).** Multi-turn rows need ``input_quality ==
   "excellent"`` and ``reward == 5``; single-turn rows need
   ``input_quality == "excellent"`` and an above-median reward. Placeholder
   ``unknown``/``reward == 0`` rows (notably Tulu 3) cannot pass this stage.
2. **Diversity backfill.** Every canonical category is topped up to at least
   100 rows with relaxed thresholds. Quality and reward only *rank* the
   candidates here; they never remove a whole category. This is the only way
   ``unknown``-quality rows enter the pool.
3. **Stratified fill.** The remaining slots are allocated proportionally to
   each category's eligible pool (largest remainder, exactly the pinned
   target) and filled in the same relaxed, deterministic order.

Run from the workspace root::

    python scripts/curate_general.py
"""

from __future__ import annotations

import hashlib
import json
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:  # allow ``python scripts/curate_general.py``
    sys.path.insert(0, str(ROOT))

from scripts.config import BANNED_TERMS, COUNTS, PATHS, SOURCE_ALLOWLIST  # noqa: E402

TARGET = COUNTS["general"]
MIN_PER_CATEGORY = 100
PERMITTED_LICENSES = {"Apache-2.0", "MIT", "ODC-BY-1.0", "CC-BY-4.0"}
REQUIRED_FIELDS = {
    "source_id", "subset_id", "messages", "task_category", "turn_count",
    "input_quality", "reward", "license",
}

REQUIRED_CATEGORIES = (
    "instruction_following",
    "information_seeking",
    "math",
    "creative_writing",
    "reasoning",
)

# The raw pool uses three vocabularies (TuluTalk title case, SmolTalk slugs,
# Tulu 3 source-derived labels). Fold them into the six canonical names.
RAW_TO_CATEGORY = {
    "General conversation": "instruction_following",
    "general": "instruction_following",
    "Information seeking": "information_seeking",
    "information-seeking": "information_seeking",
    "Advice seeking": "information_seeking",
    "advice-seeking": "information_seeking",
    "Coding & Debugging": "code",
    "coding": "code",
    "Data analysis": "code",
    "data-analysis": "code",
    "Math": "math",
    "math": "math",
    "Creative writing": "creative_writing",
    "creative-writing": "creative_writing",
    "Editing": "creative_writing",
    "editing": "creative_writing",
    "Role playing": "creative_writing",
    "role-playing": "creative_writing",
    "Reasoning": "reasoning",
    "reasoning": "reasoning",
    "Planning": "reasoning",
    "planning": "reasoning",
    "Brainstorming": "reasoning",
    "brainstorming": "reasoning",
    # Labels emitted by fetch_open_data.CATEGORY_BY_TULU_SOURCE. A wider
    # re-fetch of Tulu 3 reaches these subsets, so canonical_category() must
    # accept them or curation would crash on otherwise valid rows.
    "Instruction following": "instruction_following",
    "Multilingual": "instruction_following",
}

# Quality only orders relaxed-threshold candidates. Unknown quality (and the
# placeholder reward that accompanies it) sorts last so measured rows win
# whenever a category has enough of them.
QUALITY_SCORE = {
    "unknown": 0,
    "very poor": 1,
    "poor": 2,
    "average": 3,
    "good": 4,
    "excellent": 5,
}


def canonical_category(raw_category: str) -> str:
    """Map one raw task label onto a required canonical category name."""
    try:
        return RAW_TO_CATEGORY[raw_category]
    except KeyError as exc:
        raise ValueError(f"unmapped raw task_category: {raw_category!r}") from exc


def load_raw(path: Path) -> list[dict]:
    """Load and validate the upstream deduplicated rows."""
    records = []
    with Path(path).open(encoding="utf-8") as handle:
        for lineno, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            record = json.loads(line)
            missing = REQUIRED_FIELDS - set(record)
            if missing:
                raise ValueError(f"line {lineno}: missing fields {sorted(missing)}")
            if record["source_id"] not in SOURCE_ALLOWLIST:
                raise ValueError(f"line {lineno}: source not allowlisted: {record['source_id']!r}")
            if record["license"] not in PERMITTED_LICENSES:
                raise ValueError(f"line {lineno}: license not permitted: {record['license']!r}")
            if not isinstance(record["messages"], list) or not record["messages"]:
                raise ValueError(f"line {lineno}: empty messages")
            category = canonical_category(record["task_category"])
            if category == "code":
                continue  # no coding tasks are planned for this companion
            text = " ".join(
                str(message.get("content", "")) for message in record["messages"]
            ).lower()
            if any(term.lower() in text for term in BANNED_TERMS):
                raise ValueError(f"line {lineno}: banned term in messages")
            records.append(record)
    if not records:
        raise ValueError(f"no rows read from {path}")
    return records


def median_reward(records: list[dict]) -> float:
    """Median reward of the raw pool; used only by the primary single-turn rule."""
    return statistics.median(float(record["reward"]) for record in records)


def is_primary(record: dict, reward_median: float) -> bool:
    """Strict, measured-quality selection rule (no placeholder rows)."""
    if record["input_quality"] != "excellent":
        return False
    reward = float(record["reward"])
    if record["turn_count"] > 1:
        return reward == 5.0
    return reward > reward_median


def relaxed_rank(record: dict, index: int) -> tuple[float, float, int]:
    """Deterministic ordering for relaxed-threshold candidates.

    Higher measured quality and higher measured reward come first. An
    ``unknown`` quality score is never credited with its placeholder reward;
    it simply sorts after every measured row. The original row index is the
    final tie-breaker, making the whole build reproducible.
    """
    quality = record["input_quality"]
    reward = float(record["reward"]) if quality != "unknown" else 0.0
    return (-QUALITY_SCORE.get(quality, 0), -reward, index)


def conversation_key(record: dict) -> str:
    """Fingerprint user/assistant turns, mirroring Task 2's dedup key."""
    parts = [
        message["role"] + ":" + " ".join(str(message["content"]).split())
        for message in record["messages"]
        if message.get("role") in ("user", "assistant")
    ]
    return hashlib.sha256("\n".join(parts).encode("utf-8")).hexdigest()


def largest_remainder(weights: dict[str, int], total: int) -> dict[str, int]:
    """Split ``total`` whole slots proportionally to integer ``weights``."""
    if total < 0:
        raise ValueError("total must be non-negative")
    weight_sum = sum(weights.values())
    if total == 0 or weight_sum == 0:
        return {name: 0 for name in weights}
    exact = {name: total * weight / weight_sum for name, weight in weights.items()}
    allocation = {name: int(value) for name, value in exact.items()}
    leftover = total - sum(allocation.values())
    order = sorted(weights, key=lambda name: (-(exact[name] - allocation[name]), name))
    for name in order[:leftover]:
        allocation[name] += 1
    return allocation


def curate(
    records: list[dict],
    target: int = TARGET,
    min_per_category: int = MIN_PER_CATEGORY,
) -> list[dict]:
    """Select exactly ``target`` quality- and task-diverse general rows."""
    if target <= 0 or min_per_category <= 0:
        raise ValueError("target and min_per_category must be positive")
    if len(records) < target:
        raise RuntimeError(f"only {len(records)} raw rows; need {target}")

    reward_median = median_reward(records)
    chosen_indices: set[int] = set()
    by_category: dict[str, list[int]] = defaultdict(list)

    # Stage 1: strict primary pass.
    for index, record in enumerate(records):
        if is_primary(record, reward_median):
            category = canonical_category(record["task_category"])
            by_category[category].append(index)
            chosen_indices.add(index)
    primary_count = len(chosen_indices)

    # All rows are eligible in the relaxed stages; quality/reward only rank
    # them, so no category can be discarded for being low quality (or for
    # carrying Tulu 3's unknown/0.0 placeholders).
    ranked: dict[str, list[int]] = defaultdict(list)
    for index, record in enumerate(records):
        ranked[canonical_category(record["task_category"])].append(index)
    for category in ranked:
        ranked[category].sort(key=lambda i: relaxed_rank(records[i], i))

    # Stage 2: diversity backfill up to the per-category floor.
    for category in REQUIRED_CATEGORIES:
        need = min_per_category - len(by_category[category])
        for index in ranked[category]:
            if need <= 0:
                break
            if index in chosen_indices:
                continue
            by_category[category].append(index)
            chosen_indices.add(index)
            need -= 1
        if need > 0:
            raise RuntimeError(
                f"category {category!r} has only {len(ranked[category])} eligible rows; "
                f"cannot reach {min_per_category}"
            )

    # Stage 3: stratified fill to exactly the pinned target.
    capacity = {c: len(ranked[c]) for c in REQUIRED_CATEGORIES}
    quotas = {c: len(by_category[c]) for c in REQUIRED_CATEGORIES}
    remaining = target - sum(quotas.values())
    if remaining < 0:
        raise RuntimeError("primary + backfill already exceed the target")
    slack = {c: capacity[c] - quotas[c] for c in REQUIRED_CATEGORIES}
    extra = largest_remainder(slack, remaining)
    overflow = 0
    for category in REQUIRED_CATEGORIES:
        take = min(extra[category], slack[category])
        quotas[category] += take
        overflow += extra[category] - take
    while overflow > 0:
        room = sorted(
            (c for c in REQUIRED_CATEGORIES if quotas[c] < capacity[c]),
            key=lambda c: (-(capacity[c] - quotas[c]), c),
        )
        if not room:
            raise RuntimeError(f"cannot reach {target} rows with the eligible pool")
        category = room[0]
        take = min(overflow, capacity[category] - quotas[category])
        quotas[category] += take
        overflow -= take

    for category in REQUIRED_CATEGORIES:
        need = quotas[category] - len(by_category[category])
        for index in ranked[category]:
            if need <= 0:
                break
            if index in chosen_indices:
                continue
            by_category[category].append(index)
            chosen_indices.add(index)
            need -= 1
        if need > 0:
            raise RuntimeError(f"cannot fill quota for {category!r}: {need} rows short")

    curated = []
    for category in REQUIRED_CATEGORIES:
        for index in by_category[category]:
            record = dict(records[index])
            record["task_category"] = category
            curated.append((index, record))
    curated.sort(key=lambda pair: pair[0])  # stable, upstream order
    result = [record for _, record in curated]

    # Defensive invariants before anything is written.
    if len(result) != target:
        raise RuntimeError(f"built {len(result)} rows instead of {target}")
    if len({conversation_key(record) for record in result}) != target:
        raise RuntimeError("duplicate conversations survived curation")
    counts = Counter(record["task_category"] for record in result)
    if set(counts) != set(REQUIRED_CATEGORIES):
        raise RuntimeError(f"unexpected category set: {dict(counts)}")
    if any(counts[c] < min_per_category for c in REQUIRED_CATEGORIES):
        raise RuntimeError(f"a category is below {min_per_category}: {dict(counts)}")
    if any(record["source_id"] not in SOURCE_ALLOWLIST for record in result):
        raise RuntimeError("a row outside SOURCE_ALLOWLIST survived curation")
    return result


def write_curated(records: list[dict], path: Path) -> Path:
    """Write the curated pool as one JSON object per line."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
    return path


def main() -> None:
    raw_path = ROOT / PATHS["raw_all"]
    out_path = ROOT / PATHS["curated_general"]
    raw = load_raw(raw_path)
    curated = curate(raw)
    write_curated(curated, out_path)
    counts = Counter(record["task_category"] for record in curated)
    qualities = Counter(record["input_quality"] for record in curated)
    print(f"read {len(raw)} raw rows from {PATHS['raw_all']}")
    print(f"wrote {len(curated)} curated rows to {PATHS['curated_general']}")
    print("categories:", dict(sorted(counts.items())))
    print("qualities:", dict(sorted(qualities.items())))


if __name__ == "__main__":
    main()
