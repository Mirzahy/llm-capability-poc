"""Validation partition and isolation checks; no estimator is fitted here."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC


@pytest.fixture
def runner():
    path = Path(__file__).resolve().parents[1] / "scripts/run_exp001.py"
    spec = importlib.util.spec_from_file_location("exp001_test_runner", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_only_class_weight_parameter_changes(runner):
    base = Pipeline([("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=40000, sublinear_tf=True)),
                     ("classifier", LinearSVC(C=10, max_iter=5000, random_state=42))])
    candidate = clone(base).set_params(classifier__class_weight="balanced")
    assert runner.parameter_changes(base, candidate) == {
        "classifier__class_weight": {"baseline": None, "candidate": "balanced"}}
    candidate.set_params(classifier__C=1)
    assert "classifier__C" in runner.parameter_changes(base, candidate)


def test_test_rows_never_reach_prediction_or_metrics(runner):
    row = {"partition": "test", "text": "Do not evaluate", "label": 0}
    class ForbiddenPredictor:
        def predict(self, texts):
            raise AssertionError("Prediction must not be reached")
    for operation in (
        lambda: runner.benchmark_validation(ForbiddenPredictor(), [row]),
        lambda: runner.classify([row], np.array([0]), "test"),
        lambda: runner.route([row], [0], "test"),
    ):
        with pytest.raises(ValueError, match="Only validation"):
            operation()
    assert runner.validation_rows([row, {**row, "partition": "validation"}])[0]["partition"] == "validation"


def test_outputs_cannot_escape_or_overwrite(runner, tmp_path):
    runner.OUT = tmp_path / "experiment"
    runner.write_json("artifact.json", {"original": True})
    with pytest.raises(FileExistsError):
        runner.write_json("artifact.json", {"original": False})
    with pytest.raises(ValueError, match="escapes"):
        runner.isolated_target("../global-results.json")
    assert not (tmp_path / "global-results.json").exists()


def test_validation_routing_keeps_unresolved_and_specific_costs(runner):
    rows = [
        {"qid": "a", "partition": "validation", "label": 0, "scores": [1, 0, 1], "costs": [.1, .5, 1.]},
        {"qid": "b", "partition": "validation", "label": 2, "scores": [0, 0, 1], "costs": [.2, .6, 2.]},
        {"qid": "c", "partition": "validation", "label": -1, "scores": [0, 0, 0], "costs": [.3, .7, 3.]},
    ]
    result, records = runner.route(rows, [0, 0, 0], "synthetic")
    assert result["total_cost_usd"] == pytest.approx(.6)
    assert result["correct_answer_rate"] == pytest.approx(1/3)
    assert result["hard_to_easy"] == 1
    assert result["unresolved_n"] == 1
    assert result["unresolved_correct"] == 0
    assert all(r["partition"] == "validation" for r in records)
