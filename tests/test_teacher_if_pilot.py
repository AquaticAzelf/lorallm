"""Tests for scripts/teacher_if_pilot.py (pure constraint verifiers)."""

import random

from scripts import teacher_if_pilot as T


def test_if_items_counts_and_families():
    items = T.if_items(random.Random(5), per_family=2)
    assert len(items) == 14
    assert len({i["prompt"] for i in items}) == 14
    assert {i["family"] for i in items} == {
        "sentence_count", "keyword_times", "no_commas", "word_range",
        "end_phrase", "lowercase_all", "exact_words",
    }


def test_verify_sentence_and_keyword_counts():
    item = {"kind": "if", "family": "sentence_count", "prompt": "p", "params": {"n": 2}}
    assert T.verify_if(item, "One sentence here. Another follows.")[0]
    assert not T.verify_if(item, "Only one.")[0]
    item = {"kind": "if", "family": "keyword_times", "prompt": "p",
            "params": {"keyword": "garden", "times": 2}}
    assert T.verify_if(item, "The garden gate opened. A garden path led home.")[0]
    assert not T.verify_if(item, "The garden gate opened once.")[0]


def test_verify_other_families():
    assert T.verify_if({"family": "no_commas", "params": {}}, "Rain falls soft. Puddles form fast.")[0]
    assert not T.verify_if({"family": "no_commas", "params": {}}, "Rain, falls soft. Puddles form.")[0]
    assert T.verify_if({"family": "word_range", "params": {"lo": 3, "hi": 5}}, "one two three four")[0]
    assert not T.verify_if({"family": "word_range", "params": {"lo": 3, "hi": 5}}, "one two")[0]
    assert T.verify_if({"family": "end_phrase", "params": {"phrase": "The end."}}, "It was quiet. The end.")[0]
    assert not T.verify_if({"family": "end_phrase", "params": {"phrase": "The end."}}, "It was quiet.")[0]
    assert T.verify_if({"family": "lowercase_all", "params": {}}, "the rain falls soft today.")[0]
    assert not T.verify_if({"family": "lowercase_all", "params": {}}, "The rain falls.")[0]
    assert T.verify_if({"family": "exact_words", "params": {"words": 4}}, "one two three four")[0]
    assert not T.verify_if({"family": "exact_words", "params": {"words": 4}}, "one two three")[0]
