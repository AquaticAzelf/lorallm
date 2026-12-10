"""Tests for scripts/programmatic_if.py (answers verified by construction)."""

from scripts import programmatic_if as P
from scripts.teacher_if_pilot import verify_if


def test_make_items_all_families_verify():
    pairs = P.make_items(seed=11, per_family=4)
    assert len(pairs) == 28
    families = {item["family"] for item, _ in pairs}
    assert families == {
        "sentence_count", "keyword_times", "no_commas", "word_range",
        "end_phrase", "lowercase_all", "exact_words",
    }
    for item, text in pairs:
        ok, reason, _ = verify_if(item, text)
        assert ok, (item["family"], reason, text)


def test_exact_words_counts_match():
    pairs = P.make_items(seed=3, per_family=5)
    for item, text in pairs:
        if item["family"] == "exact_words":
            assert len(text.replace(".", "").split()) == item["params"]["words"]


def test_make_items_deterministic():
    a = P.make_items(seed=11, per_family=2)
    b = P.make_items(seed=11, per_family=2)
    assert [(i["prompt"], t) for i, t in a] == [(i["prompt"], t) for i, t in b]
