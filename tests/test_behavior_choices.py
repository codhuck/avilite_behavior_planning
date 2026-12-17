"""Scenario identity, observation boundaries and failure-result checks."""

import importlib
import importlib.util
from dataclasses import replace
from pathlib import Path

import pytest
from avlite.c40_execution.c49_settings import ExecutionSettings


@pytest.fixture
def api():
    path = Path(__file__).parents[1] / "tools/_bootstrap.py"
    spec = importlib.util.spec_from_file_location("choice_test_bootstrap", path)
    bootstrap = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bootstrap)
    plugin = bootstrap.load_plugin()
    settings = ExecutionSettings.model_dump()
    yield importlib.import_module(plugin.__name__ + ".scenarios.behavior_choices")
    for key, value in settings.items():
        setattr(ExecutionSettings, key, value)


def test_matrix_is_fixed_and_covers_choices(api):
    cases = api.choice_cases()
    assert cases == api.choice_cases()
    assert len(cases) == len({case.name for case in cases}) == 13
    assert {c.family for c in cases} == {"bus", "crossing", "exit", "readiness", "observations"}
    assert {c.traffic_count for c in cases if c.family == "exit"} == {1, 2, 3}


@pytest.mark.parametrize(
    "changes",
    [
        dict(speed=float("nan")),
        dict(fault_duration=-1),
        dict(traffic_speed=0),
        dict(lane_width=1),
        dict(family="fake"),
    ],
)
def test_reject_invalid_case(api, changes):
    with pytest.raises(ValueError):
        replace(api.choice_cases()[0], **changes)


def test_actor_identity_survives_traffic_departure(api):
    fixture = api.BehaviorChoiceFixture(api.ChoiceCase("identities", "bus", traffic_count=3))
    try:
        initial = fixture.actors_at(0)
        ids = [a.agent_id for a in initial]
        assert len(ids) == len(set(ids)) == 4
        late = fixture.actors_at(30)
        assert len(late) == 1 and late[0].agent_id == fixture.bus.agent_id
        assert late[0].agent_id != initial[-1].agent_id
    finally:
        fixture.ex.stop()


def test_no_script_timing_in_behavior_context(api):
    fixture = api.BehaviorChoiceFixture(api.ChoiceCase("cross", "crossing"))
    try:
        fixture.tick()
        first = fixture.context(fixture.ex)
        fixture.crossing_started = 500
        assert fixture.context(fixture.ex) == first
        assert not first.yield_required
    finally:
        fixture.ex.stop()


def test_short_run_cannot_be_reported_as_success(api):
    fixture = api.BehaviorChoiceFixture(api.ChoiceCase("short", "exit"))
    result = fixture.run(limit=4)
    assert not result["passed"]
    assert not result["checks"]["completed"]
    assert result["checks"]["no_contacts"]


def test_observation_fault_keeps_last_timestamp(api):
    fixture = api.BehaviorChoiceFixture(api.ChoiceCase("loss", "observations", fault_duration=2))
    try:
        fixture.tick()
        stamp = fixture.ex.pm.behavior_observed_at
        fixture.fault_started = fixture.ex.elapsed_sim_time
        for _ in range(10):
            row = fixture.tick()
        assert row["observed_at"] == stamp
        assert not fixture.context(fixture.ex).fresh()
        assert fixture.task.reason == "observation_unavailable"
    finally:
        fixture.ex.stop()


def test_readiness_fault_refuses_route_without_replacing_planner(api):
    fixture = api.BehaviorChoiceFixture(api.ChoiceCase("pending", "readiness", fault_duration=2))
    try:
        planner = fixture.ex.local_planner
        fixture.skills.unavailable = True
        context = fixture.context(fixture.ex)
        assessment = fixture.skills.assess(fixture.ex, api.BehaviorAction.BYPASS, context)
        assert not assessment.ready and not assessment.allowed
        assert fixture.ex.local_planner is planner
    finally:
        fixture.ex.stop()


def test_exit_traffic_moves_in_departure_direction(api):
    fixture = api.BehaviorChoiceFixture(api.ChoiceCase("exit", "exit", traffic_count=3))
    try:
        before = [(a.agent_id, a.x) for a in fixture.actors_at(0)]
        after = fixture.actors_at(1)
        assert all(a.theta == 0 and a.velocity > 0 for a in after)
        assert all(a.x > dict(before)[a.agent_id] for a in after)
    finally:
        fixture.ex.stop()
