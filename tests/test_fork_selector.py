"""Regression checks for training and using the optional fork policy."""

import importlib
from dataclasses import asdict, replace
from pathlib import Path

import pytest


@pytest.fixture
def runner(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "tools"))
    return importlib.import_module("check_fork_selector")


@pytest.fixture
def api(runner):
    return runner.api


def observed(api, *, speed=1.5, streak=6, matches=6, age=0, extra=None):
    lead = dict(age=age, lane=3.25, hits=6, position=1.0, sigma=0.01, speed=speed)
    lead.update(extra or {})
    return api.view([lead], 1, streak, matches, 2, 48, 21, 25)


def test_model_only_receives_current_observations(api):
    a = observed(api)
    assert a == observed(api, extra={"id": 100, "departure": 1000, "obstacle_at": 5})
    assert a.clearance == 14
    assert set(asdict(a)) == {"budget", "main", "branch", "moving", "clearance"}
    assert not observed(api, speed=0).moving


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(streak=5),
        dict(matches=5),
        dict(age=1),
        dict(speed=float("nan")),
        dict(extra={"sigma": 0.21}),
    ],
)
def test_unavailable_road_is_never_ranked(api, kwargs):
    assert observed(api, **kwargs) is None
    assert api.ForkSelector((10, 0, 0), 0, 0.05).select(None, "ready") is None


@pytest.mark.parametrize("state", ["rejected", "failed", "closed", "stale", "consumed", "unknown"])
def test_unusable_job_cannot_be_selected(api, state):
    assert api.ForkSelector((10, 0, 0), 0, 0.05).select(observed(api), state) is None


def test_measured_wait_changes_close_decision(api):
    policy = api.ForkSelector((1, 0, 0), 0, 0.05)
    scene = api.ForkView(20.01, 20, 20, False, 0)
    near = replace(scene, main=19.2)
    assert policy.select(near, "ready").road == "branch"
    assert policy.select(near, "pending").road == "main"
    assert policy.select(near, "idle").branch_s == 20.05
    assert policy.select(scene, "pending").road == "branch"
    assert policy.select(replace(scene, budget=22), "ready").road == "main"


def test_same_drive_time_different_preparation_costs(api):
    pairs = [api.Pair(observed(api, speed=v), t, 21.4, 0) for v, t in [(0, 29), (1, 26), (2, 21)]]
    model = api.ForkSelector.fit(pairs, [0.05, 0.1, 0.05])
    shifted = [replace(p, branch_s=p.branch_s + 1.5, preparation_s=1.5) for p in pairs]
    assert api.ForkSelector.fit(shifted, [0.05]) == model
    assert model.pending_s == 0.05
    assert model.select(pairs[0].scene, "ready").road == "branch"
    assert model.select(pairs[-1].scene, "ready").road == "main"
    assert model.select(pairs[0].scene, "pending").branch_s == pytest.approx(21.45)


@pytest.mark.parametrize("delays", [[], [-0.1], [float("nan")], [1.2]])
def test_corrupt_timing_input(api, delays):
    with pytest.raises(ValueError):
        api.ForkSelector.fit([api.Pair(observed(api, speed=v), 25, 21, 0) for v in (0, 1)], delays)


def test_no_inference_from_single_lead_type(api):
    with pytest.raises(ValueError):
        api.ForkSelector.fit([api.Pair(observed(api), 25, 21, 0)], [0.05])


def test_matrix_is_paired_and_separate(runner):
    cases = list(runner.scene.cases())
    assert len(cases) == 12 and len({c.seed for c in cases}) == 6
    for a, b in zip(cases[::2], cases[1::2]):
        assert {a.policy, b.policy} == {"learned", "rules"}
        assert replace(a, name=b.name, policy=b.policy) == b
        assert a.preparation == 0 and a.speed == 3
    assert not {c.seed for c in cases} & {
        c.seed for c in importlib.import_module("check_traffic_fork").suite.cases()
    }


def test_choice_never_changes_fixed_experiment_config(runner, monkeypatch):
    case = next(c for c in runner.scene.cases() if c.policy == "learned")
    sim = runner.scene.SelectorTrial(case, None, runner.api.ForkSelector((12, 0, 0), 0, 0.05))
    try:

        def fail(self, row):
            self.spec = replace(self.spec, strategy="branch")
            raise RuntimeError("failed selection")

        monkeypatch.setattr(runner.scene.AsyncForkTrial, "choose", fail)
        with pytest.raises(RuntimeError):
            sim.choose({})
        assert sim.spec is case
    finally:
        sim.job.close()


def test_timing_consistency(runner, tmp_path):
    train = importlib.import_module("train_fork_selector")
    f = tmp_path / "timing.csv"
    f.write_text(
        "mode,state,name,selection_delay_s,deferred_ticks,pick_s,request_s\nrequested,consumed,x,0.05,1,2.3,2.2\n"
    )
    with pytest.raises(ValueError, match="clocks"):
        list(train.waits(f))
