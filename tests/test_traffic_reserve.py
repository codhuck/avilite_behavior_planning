"""Observation-based approach limits and offline feasibility checks."""

import importlib
import importlib.util
from dataclasses import replace
from pathlib import Path

import pytest


@pytest.fixture(scope="module")
def policy():
    spec = importlib.util.spec_from_file_location(
        "reserve_bootstrap", Path(__file__).parents[1] / "tools/_bootstrap.py"
    )
    env = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(env)
    return importlib.import_module(env.load_plugin().__name__ + ".planning.traffic_reserve")


def lead(**kwargs):
    return dict(
        dict(id=9, position=0.0, speed=0.0, lane=3.25, length=4.0, age=0.0, hits=7, sigma=0.08),
        **kwargs,
    )


@pytest.mark.parametrize("side", (-1, 1))
def test_creep_does_not_admit_or_cross_observation_line(policy, side):
    p = policy.StagedApproach()
    t = lead(lane=side * 3.25)
    d = p.step([t], -11.0, 0, side)
    assert not d.veto and d.limit == d.ceiling == 1.6
    assert not p.admitted
    assert p.step([t], -8.7, 0, side).veto == (9,)
    assert p.step([t], -9.4, 1.5, side).veto == (9,)
    assert not p.admitted
    assert not p.step([dict(t, speed=1.2)], -9.0, 0, side).veto
    assert p.admitted == {9}


@pytest.mark.parametrize(
    "fields",
    [
        dict(hits=5),
        dict(age=0.01),
        dict(speed=-0.5),
        dict(sigma=0.3),
        dict(position=-3.0),
        dict(position=float("nan")),
        dict(length=10.0),
    ],
)
def test_ineligible_leader_never_allows_creep(policy, fields):
    assert policy.StagedApproach().step([lead(**fields)], -11.0, 0, 1).veto == (9,)


def test_no_permission_on_expiry_or_identity_change(policy):
    p = policy.StagedApproach()
    assert not p.step([lead()], -11, 0, 1).veto
    assert p.step([], -11, 0, 1).veto == (9,)
    assert p.step([lead(id=10)], -11, 0, 1).veto == (9, 10)


def test_lost_admitted_leader(policy):
    p = policy.StagedApproach()
    p.step([lead(speed=2.0)], -11, 0, 1)
    assert p.admitted == {9}
    assert p.step([lead(age=0.1)], -11, 0, 1).veto == (9,)


@pytest.mark.parametrize("side", (-1, 1))
def test_slow_only_before_nearby_lingering_or_returning_vehicle(policy, side):
    cap = policy.crossing_ceiling
    t = lead(lane=0, position=side * 6.0)
    assert cap([t], -9) == 1.8
    assert cap([dict(t, speed=-side * 0.8)], -9) == 1.8
    assert cap([dict(t, speed=side * 0.8)], -9) is None
    assert cap([dict(t, speed=side * 0.8, age=0.05)], -9) == 1.8
    assert cap([dict(t, position=side * 9)], -9) is None
    assert cap([t], -2) is None
    assert cap([], -9) is None


def test_cases_change_one_switch_per_pair(policy):
    suite = importlib.import_module(policy.__package__.split(".")[0] + ".scenarios.traffic_reserve")
    cases = list(suite.cases())
    assert len(cases) == len({c.name for c in cases}) == 32
    for a, b in zip(cases[::2], cases[1::2]):
        assert not a.reserve and replace(a, name=b.name, reserve=True) == b
    assert {c.crossing_speed for c in cases if c.layout == "late"} == {0, 1.5, 2.5, 3.5}


def test_deadline_bounds_are_distinct(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "tools"))
    audit = importlib.import_module("audit_traffic_reserve")
    c = next(c for c in audit.suite.cases() if c.name == "early-new")
    row = dict(x=0.0, y=0.0, time=3, speed=0.0, state="RUNNING")
    bounds = audit.deadline(c, [row])
    assert not bounds["too_late_from_stop"] and bounds["too_late_if_following"]
    assert bounds["shortfall_m"] > 0
    assert audit.deadline(c, [dict(row, time=10)])["too_late_from_stop"]
    assert not audit.deadline(replace(c, departure=0, cruise=3), [row])["too_late_if_following"]
    x, y = audit.geometry(c)[-1]
    finish = dict(
        row, time=24, x=x, y=y, state="COMPLETE", collision=False, contacts=0, outside=False
    )
    assert audit.deadline(c, [finish])["by_24"]
    assert not audit.deadline(c, [dict(finish, time=24.05)])["by_24"]
    assert not audit.deadline(c, [dict(finish, collision=True)])["by_24"]
