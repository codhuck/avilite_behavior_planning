"""Checks for paired first proposals in the reactive traffic study."""

from pathlib import Path

import pytest


@pytest.fixture
def analysis(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "tools"))
    import analyze_guidance

    return analyze_guidance


@pytest.fixture
def runs():
    return [
        dict(
            ego_inputs=[[i] for i in range(10)],
            refinements=[dict(action="pass", phase="entry", start=0.2, seed=17)] if i else [],
        )
        for i in range(5)
    ]


def test_midpoint_is_included(analysis, runs):
    runs[3]["ego_inputs"][8] = [-1]
    assert len(analysis.initial_check(runs)) == 4
    runs[3]["ego_inputs"][7] = [-1]
    with pytest.raises(ValueError, match="Different observations"):
        analysis.initial_check(runs)


def test_no_pass_and_missing_arm(analysis, runs):
    runs[1]["refinements"].clear()
    with pytest.raises(ValueError, match="Missing first"):
        analysis.initial_check(runs)
    for record in runs:
        record["refinements"].clear()
    assert analysis.initial_check(runs) is None


@pytest.mark.parametrize("field", ["start", "seed", "phase", "action"])
def test_mismatched_request(analysis, runs, field):
    runs[4]["refinements"][0][field] = None
    with pytest.raises(ValueError, match="First requests differ"):
        analysis.initial_check(runs)
