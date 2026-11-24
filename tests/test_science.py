"""Synthetic invariant tests; no paid inference and no benchmark required."""
from itertools import product

import numpy as np
import pytest

from capability_poc.data import label, question_id, request_text, success, valid_cost
from capability_poc.experiments import oracle_choices, route_outcomes
from capability_poc.prepare import aligned_records, complete_ids, group_and_split


def test_labels_exhaustive_and_nonmonotonic():
    for scores in product((0, 1), repeat=3):
        assert label(list(scores)) == next((i for i, s in enumerate(scores) if s), -1)
    assert label([1, 0, 0]) == 0
    assert label([0, 1, 0]) == 1
    assert label([0, None, 1]) is None
    assert label([1, None, 0]) is None  # incomplete evaluations explicitly excluded


def test_scores_and_costs_fail_closed():
    assert success(None) is None
    assert success(1.0) == 1
    with pytest.raises(ValueError):
        success(.8)
    assert not valid_cost(None)
    assert not valid_cost(float("nan"))
    assert not valid_cost(-1)
    assert valid_cost(0)


def test_alignment_does_not_join_same_index_different_questions():
    def run(model, text):
        return (None, {"records": [{"index": 1, "origin_query": text, "score": 1, "cost": .1}]})
    runs = {("simpleqa", "test", "a"): run("a", "Who wrote this?"),
            ("simpleqa", "test", "b"): run("b", "What is that?")}
    maps, texts, checks = aligned_records(runs, ["a", "b"])
    assert complete_ids(maps["simpleqa"], ["a", "b"]) == []
    assert checks[0]["indices_with_multiple_texts"] == 1
    assert question_id(" a   b ") == question_id("a b")


def test_duplicate_conflicting_results_excluded():
    obj = {"records": [{"index": 1, "origin_query": "same", "score": 1, "cost": .1},
                       {"index": 2, "origin_query": "same", "score": 0, "cost": .1}]}
    maps, _, _ = aligned_records({("simpleqa", "test", "a"): (None, obj)}, ["a"])
    assert complete_ids(maps["simpleqa"], ["a"]) == []


def test_starter_code_preserved_without_generated_answer():
    r = {"origin_query": "Implement f", "prompt": "Implement f\n### Format: You will use the following starter code to write a solution\n```python\ndef f(x):\n    pass\n```\n### Answer:", "raw_output": "secret generated answer"}
    text = request_text(r, "livecodebench")
    assert "def f(x):" in text
    assert "secret" not in text
    assert "### Answer" not in text


def test_group_split_is_reproducible_and_no_near_duplicate_leakage():
    texts = [f"Distinct request number {i} about item {chr(65+i)}" for i in range(25)]
    texts += [texts[0].lower()]
    ids = [str(i) for i in range(len(texts))]
    a, pairs = group_and_split(ids, texts)
    b, _ = group_and_split(ids, texts)
    assert a == b
    assert a["0"]["partition"] == a["25"]["partition"]
    assert set(v["partition"] for v in a.values()) == {"train", "validation", "test"}
    group_parts = {}
    for row in a.values():
        group_parts.setdefault(row["group"], set()).add(row["partition"])
    assert all(len(parts) == 1 for parts in group_parts.values())


def test_routing_uses_specific_costs_and_preserves_unresolved():
    scores = [[1, 0, 1], [0, 1, 1], [0, 0, 0]]
    costs = [[.9, .2, .1], [.1, .3, .8], [.05, .2, .7]]
    choices = oracle_choices(scores, costs)
    np.testing.assert_array_equal(choices, [2, 1, 0])
    correct, bills = route_outcomes(scores, costs, choices)
    assert correct.sum() == 2
    assert bills.sum() == pytest.approx(.45)
    correct, bills = route_outcomes(scores, costs, [0, 0, 0])
    assert correct.sum() == 1
    assert bills.sum() == pytest.approx(1.05)
    with pytest.raises(ValueError):
        route_outcomes([[None, 1, 1]], [[.1, .2, .3]], [0])


def test_real_splits_if_prepared():
    from capability_poc.data import DATA, DATASETS
    import json
    for ds in DATASETS:
        path = DATA / "processed" / f"{ds}.json"
        if not path.exists():
            continue
        rows = json.loads(path.read_text(encoding="utf-8"))
        assert len({r["qid"] for r in rows}) == len(rows)
        groups = {}
        for r in rows:
            assert r["qid"] == question_id(r["text"])
            assert r["label"] == label(r["scores"])
            assert len(r["costs"]) == 3
            groups.setdefault(r["group"], set()).add(r["partition"])
        assert all(len(p) == 1 for p in groups.values())
