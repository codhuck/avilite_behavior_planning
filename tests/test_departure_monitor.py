"""Observation timing, geometric vetoes, and a live S-bend regression."""

import importlib
import importlib.util
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from avlite.c40_execution.c49_settings import ExecutionSettings
from shapely.geometry import LineString


@pytest.fixture
def api():
    spec = importlib.util.spec_from_file_location(
        "departure_bootstrap", Path(__file__).parents[1] / "tools/_bootstrap.py"
    )
    bootstrap = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bootstrap)
    name = bootstrap.load_plugin().__name__
    settings = ExecutionSettings.model_dump()
    yield SimpleNamespace(
        plan=importlib.import_module(name + ".planning.departure_monitor"),
        visibility=importlib.import_module(name + ".planning.occlusion"),
        occlusion=importlib.import_module(name + ".scenarios.occlusion"),
        rolling=importlib.import_module(name + ".planning.approach_yield"),
        approach=importlib.import_module(name + ".scenarios.approach_yield"),
        scenes=importlib.import_module(name + ".scenarios.departure_monitor"),
        context=importlib.import_module(name + ".planning.behavior_policy").BehaviorContext,
    )
    for key, value in settings.items():
        setattr(ExecutionSettings, key, value)


def car(key=10, x=10.0, y=3.0, heading=-math.pi / 2, speed=0.0):
    return SimpleNamespace(
        agent_id=key, x=x, y=y, theta=heading, velocity=speed, width=1.8, length=4.0
    )


@pytest.fixture
def observation(api):
    monitor = api.plan.DepartureMonitor()
    line = LineString([(0, 0), (50, 0)])
    ego = car(0, 9, 0, 0)

    def update(t, *actors, age=0):
        return monitor.update(line, ego, actors, api.context(t + age, t, True))

    return monitor, update, ego


def test_quiet_is_provisional_and_only_accumulates_at_rest(observation):
    monitor, update, ego = observation
    ego.velocity = 2.0
    for i in range(16):
        assert update(i / 5, car())
    ego.velocity = 0
    for i in range(13):
        assert update(3.2 + i / 5, car(x=10 + (-1) ** i * 0.03))
    assert not update(5.7, car())
    assert monitor.tracks[10].state == "parked_candidate"
    assert update(5.8, car(speed=0.2))
    assert monitor.tracks[10].state == "departing"
    assert not update(6.0, car(y=-6.0, speed=2.0))


def test_duplicate_stale_missing_and_delayed_frames(observation):
    monitor, update, _ = observation
    for i in range(13):
        assert update(i / 5, car())
    assert update(2.4, car(speed=1))
    assert update(2.3, car(speed=1))
    assert update(2.5, car(), age=0.4)
    assert monitor.tracks[10].state == "observe"
    assert update(2.5)
    assert update(2.6, car())
    assert update(5.2, car())
    assert update(5.4, car(x=float("nan")))
    assert monitor.tracks[10].quiet_since is None


def test_ignore_departure_ray_pointing_away(observation):
    monitor, update, _ = observation
    assert not update(0, car(heading=math.pi / 2), car(11, x=4), car(12, speed=2))
    assert not monitor.tracks


def test_separate_tracks_do_not_share_quiet_time(observation):
    monitor, update, _ = observation
    for i in range(13):
        assert update(i / 5, car())
    assert update(2.5, car(), car(11))
    assert monitor.tracks[10].state == "parked_candidate"
    assert monitor.tracks[11].state == "observe"
    assert update(2.6, car())
    assert update(2.7, car(), car(11, y=2.85))
    assert monitor.tracks[11].state == "departing"


@pytest.mark.parametrize("side", [1, -1])
def test_refuge_geometry_and_speed_envelope(api, side):
    case = api.scenes.DepartureCase("check", 97000, False, side, 3.25)
    f = api.scenes.Monitored(case, False)
    try:
        ego = f.ex.pm.ego_vehicle
        actor = f.actors_at(3.0)[0]
        pocket = api.plan.find_refuge(f.nominal, ego, actor, f.area, 0.5)
        assert pocket is not None
        np.testing.assert_allclose(pocket.path[[0, -1]], f.nominal[[0, -1]], atol=1e-12)
        assert api.plan.find_refuge(f.nominal, ego, actor, f.line.buffer(1.2), 0.5) is None
        ego.x, ego.y = pocket.path[86]
        ego.velocity = 3.0
        actor.velocity = 1.0

        def reachable():
            return api.plan.can_reach_refuge(pocket.path[86:], ego, actor, 3.0, 0.5, f.area, pocket)

        assert reachable()
        actor.velocity = 2.1
        assert not reachable()
        actor.velocity = 1.0
        actor.theta += 0.3
        assert not reachable()
        actor.theta -= 0.3
        actor.agent_id += 1
        assert not reachable()
        actor.agent_id -= 1
        ego.velocity = 0.0
        assert not reachable()
    finally:
        f.ex.stop()


@pytest.mark.parametrize("departure,expected", [(None, "parked_candidate"), (7.0, "departing")])
def test_same_initial_observations_then_different_behavior(api, departure, expected):
    case = api.scenes.DepartureCase("check", 97000, False, 1, 3.25, departure=departure)
    f = api.scenes.Monitored(case, False)
    try:
        for _ in range(170):
            row = f.tick()
            assert not row["collision"] and not row["outside"]
        assert f.records[130]["departure"] == {"3": "observe"}
        assert row["departure"] == {"3": expected}
        assert row["refuge"] == (departure is None)
        assert (row["speed"] > 0.05) == (departure is None)
    finally:
        f.ex.stop()


@pytest.mark.parametrize("prepared", [True, False])
def test_moving_observation_requires_an_admitted_refuge(api, prepared):
    m = api.rolling.ApproachMonitor()
    line = LineString([(0, 0), (40, 0)])
    ego = car(0, 0, 0, 0, 3.0)
    if prepared:
        m.prepared_id = 10
    for i in range(26):
        ego.x = 3 * i / 10
        assert not m.update(line, ego, [car()], api.context(i / 10, i / 10, True))
    ego.x = 9.0
    assert m.update(line, ego, [car()], api.context(2.6, 2.6, True)) is not prepared
    assert m.tracks[10].state == ("parked_candidate" if prepared else "observe")


def test_relabel_only_with_unique_match_and_fresh_observations(api):
    m = api.rolling.ApproachMonitor()
    line = LineString([(0, 0), (40, 0)])
    ego = car(0, 0, 0, 0, 3.0)
    m.update(line, ego, [car()], api.context(0, 0, True))
    m.prepared_id = 10
    m.update(line, ego, [car(11)], api.context(0.6, 0.1, True))
    assert m.relabels == 0
    m.update(line, ego, [car(12)], api.context(0.2, 0.2, True))
    assert m.relabels == 1 and m.prepared_id == 12
    assert m.tracks[12].quiet_since == 0.0
    m.update(line, ego, [car(13), car(14)], api.context(0.25, 0.25, True))
    assert m.relabels == 1 and m.prepared_id == 12
    assert m.tracks[13].quiet_since == 0.25


@pytest.mark.parametrize(
    "gap,actor", [(0.5, car(11)), (0.2, car(11, x=13.0)), (0.2, car(11, heading=0.0))]
)
def test_relabel_rejects_missing_or_incompatible_history(api, gap, actor):
    m = api.rolling.ApproachMonitor()
    line = LineString([(0, 0), (40, 0)])
    ego = car(0, 9, 0, 0)
    assert m.update(line, ego, [car()], api.context(0, 0, True))
    assert m.update(line, ego, [actor], api.context(gap, gap, True))
    assert m.relabels == 0 and m.tracks[10].quiet_since is None


@pytest.mark.parametrize("side", [1, -1])
def test_approach_path_preserves_endpoints_and_permitted_area(api, side):
    c = api.scenes.DepartureCase("refuge", 97000, False, side, 3.25, departure=None)
    f = api.approach.Approach(c, False)
    try:
        for _ in range(100):
            row = f.tick()
            assert not row["collision"] and not row["outside"]
        assert row["prepared"] == "clear" and row["speed"] > 2.0
        assert row["departure"] == {"3": "parked_candidate"}
        path = f.skills.departure_refuge.path
        np.testing.assert_allclose(path[[0, -1]], f.nominal[[0, -1]], atol=1e-10)
        assert f.area.covers(LineString(path))
        assert (
            api.rolling.approach_refuge(
                f.nominal, f.line, f.ex.pm.ego_vehicle, f.actors_at(5)[0], f.line.buffer(1.0), 0.5
            )
            is None
        )
    finally:
        f.ex.stop()


@pytest.mark.parametrize("start,expected", [(5.85, "yield"), (10.25, "continue")])
def test_early_yield_or_clear_exit_with_changed_track_id(api, start, expected):
    c = api.approach.RelabelCase("relabel", 97000, False, 1, 3.25, departure=start, change_at=3.0)
    f = api.approach.Relabelled(c, False)
    try:
        for _ in range(900):
            row = f.tick()
            assert not row["collision"] and not row["outside"]
            if row["state"] == "COMPLETE":
                break
        assert row["state"] == "COMPLETE"
        assert row["relabels"] == 1 and row["encounter"] == expected
        assert f.skills.departure_refuge.actor_id == 73
        assert f.min_gap >= 0.5
        if expected == "continue":
            assert row["exit_clear"] and row["time"] < 24
    finally:
        f.ex.stop()


@pytest.fixture
def observed(api):
    monitor = api.visibility.VisibilityMonitor()
    line = LineString([(0, 0), (50, 0)])
    ego = car(0, 9, 0, 0)

    def update(t, *actors, age=0):
        return monitor.update(line, ego, actors, api.context(t + age, t, True))

    assert update(0, car())
    monitor.prepared_id = 10
    return monitor, update


@pytest.mark.parametrize("other", [car(11), car(11, x=10.04), car(12)])
def test_split_detection_waits_for_unique_match(observed, other):
    m, update = observed
    assert update(0.2)
    assert update(0.6, car(11), other)
    assert m.missing == m.ambiguous == {10}
    assert m.prepared_id == 10 and not m.relabels and not m.recovered
    assert update(0.6, car(11))
    assert update(0.7, car(11), age=0.5)
    assert m.missing == {10}
    assert update(0.8, car(11))
    assert not m.missing and not m.ambiguous
    assert m.relabels == m.recovered == 1 and m.prepared_id == 11
    assert m.tracks[11].quiet_since == 0.8


@pytest.mark.parametrize(
    "unrelated", [car(x=10.3), car(y=4.0), car(heading=0.0), car(speed=float("nan"))]
)
def test_old_id_alone_cannot_resolve_loss(observed, unrelated):
    m, update = observed
    assert update(0.1)
    assert update(0.2, unrelated)
    assert update(10.0)
    assert m.missing == {10} and m.tracks[10].seen == 0
    assert m.tracks[10].quiet_since is None


def test_one_return_cannot_claim_two_histories(api):
    m = api.visibility.VisibilityMonitor()
    line = LineString([(0, 0), (40, 0)])
    ego = car(0, 9, 0, 0)
    m.update(line, ego, [car(), car(11, x=10.1)], api.context(0, 0, True))
    assert m.update(line, ego, [car(12, x=10.05)], api.context(0.2, 0.2, True))
    assert m.ambiguous == m.missing == {10, 11} and not m.relabels


def test_expired_quiet_time_is_not_transferred(observed):
    m, update = observed
    for i in range(1, 14):
        update(i / 5, car())
    assert m.tracks[10].state == "parked_candidate"
    assert update(2.7) and update(2.8, car(77))
    for i in range(1, 13):
        assert update(2.8 + i / 5, car(77))
    assert not update(5.4, car(77))
    assert m.tracks[77].state == "parked_candidate"


@pytest.mark.parametrize("invalid", [-1.0, float("nan"), float("inf")])
def test_invalid_startup_delay_is_rejected(api, invalid):
    route = LineString([(0, 0), (15, 0)])
    assert (
        api.occlusion.stopping_conflict(
            route.coords, car(0, 0, 0, 0), [], 3, 0.5, route.buffer(6), startup_seconds=invalid
        )
        == "invalid_stopping_state"
    )


def test_terminal_window_accounts_for_actor_distance_and_age(api):
    points = [(0.0, 0.0), (12.0, 0.0)]
    ego = car(0, 0, 0, 0, 3)

    def margin(x, age=0):
        return api.visibility.terminal_margin(points, ego, car(3, x, 0, 0, 2), 3.0, 0.5, age)

    assert margin(-18.0) < 0 < margin(-19.0)
    assert margin(-19.0, 0.2) == pytest.approx(margin(-19.0) - 0.2)


@pytest.mark.parametrize("start,duration", [(None, None), (7.0, None), (7.0, 0.8)])
def test_observation_loss_preserves_scoring_and_quiet_reset(api, start, duration):
    c = api.occlusion.LossCase(
        "loss",
        97000,
        False,
        1,
        3.25,
        departure=start,
        duration=duration,
        change_id=True,
        ambiguous_seconds=0.6,
    )
    f = api.occlusion.Rolling(c, False)
    try:
        for _ in range(125):
            row = f.tick()
            if 2.8 < row["time"] < 3.4:
                assert 3 in f.previous_bodies and row["visible"] == []
                assert row["missing"] == [3] and "gap" in row
            if duration and 3.7 < row["time"] < 4.0:
                assert row["ambiguous"] == [3] and not row["relabels"]
                assert set(row["visible"]) == {73, 74}
        assert f.min_gap >= 0.5
        if duration is None:
            assert row["speed"] < 0.05 and row["missing"] == [3] and not row["recovered"]
        else:
            assert row["recovered"] == row["relabels"] == 1
            assert not row["missing"]
    finally:
        f.ex.stop()


def test_committed_vehicle_does_not_stop_in_crossing_on_short_gap(api):
    c = api.occlusion.LossCase(
        "crossing", 97000, False, 1, 3.25, departure=7.0, hide_at=7.6, duration=0.75
    )
    f = api.occlusion.Rolling(c, False)
    try:
        for _ in range(280):
            row = f.tick()
            assert not row["collision"] and not row["outside"]
        assert any(t["protected"] and t["missing"] for t in f.records)
        assert row["recovered"] == 1 and f.min_gap >= 0.5
    finally:
        f.ex.stop()
