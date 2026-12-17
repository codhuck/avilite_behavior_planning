"""Evaluation accounting must not inflate success by dropping failed responses."""

import importlib.util
import sys
from pathlib import Path

import pytest


@pytest.fixture
def scorer(monkeypatch):
    root = Path(__file__).resolve().parents[1] / "tools"
    monkeypatch.syspath_prepend(str(root))
    name = "isolated_natural_plan_scorer"
    spec = importlib.util.spec_from_file_location(name, root / "score_natural_plan_repair.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    yield module
    sys.modules.pop("prepare_natural_plan_repair", None)


def fixtures(count):
    inputs = [dict(identity=str(i), prefix="", suffix="") for i in range(count)]
    references = [
        dict(identity=str(i), target="A B", cities="A B", durations="") for i in range(count)
    ]
    return inputs, references


def prefix_score(cities, durations, parsed):
    return parsed[:2] == ["A", "B"]


def test_missing_empty_and_malformed_stay_in_denominator(scorer):
    inputs, references = fixtures(4)
    result = scorer.evaluate(
        inputs,
        references,
        [
            dict(identity="0", replacement="A B"),
            dict(identity="1", replacement=""),
            dict(identity="2", replacement=None),
        ],
        str.split,
        prefix_score,
    )
    assert result["total"] == 4 and result["received"] == 3
    assert result["official_passed"] == result["strict_parsed_length_passed"] == 1
    assert [row["status"] for row in result["results"]] == ["ok", "empty", "malformed", "missing"]


def test_reports_official_prefix_acceptance_separately(scorer):
    inputs, references = fixtures(1)
    result = scorer.evaluate(
        inputs, references, [dict(identity="0", replacement="A B C")], str.split, prefix_score
    )
    assert result["official_passed"] == 1
    assert result["strict_parsed_length_passed"] == 0


@pytest.mark.parametrize("identities", [("0", "0"), ("unknown",)])
def test_rejects_duplicate_or_unmatched_predictions(scorer, identities):
    inputs, references = fixtures(1)
    with pytest.raises(ValueError):
        scorer.evaluate(
            inputs,
            references,
            [dict(identity=i, replacement="A B") for i in identities],
            str.split,
            prefix_score,
        )


def test_reference_must_pass_before_model_is_scored(scorer):
    inputs, references = fixtures(1)
    references[0]["target"] = "wrong"
    with pytest.raises(ValueError, match="Reference rejected"):
        scorer.evaluate(inputs, references, [], str.split, prefix_score)
