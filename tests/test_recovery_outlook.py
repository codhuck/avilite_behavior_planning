"""Regression tests for the shared-control CARLA experiment."""

import importlib
import sys
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture(scope="module")
def api():
    path = str(Path(__file__).parents[1] / "tools")
    sys.path.insert(0, path)
    try:
        from _bootstrap import load_plugin

        plugin = load_plugin().__name__
        yield tuple(
            importlib.import_module(plugin + suffix)
            for suffix in (
                ".planning.recovery_choice",
                ".planning.recovery_outlook",
                ".scenarios.recovery_study",
            )
        )
    finally:
        sys.path.remove(path)


def test_stopping_prefix_and_buffer(api):
    p, _, _ = api
    person = p.Track("person", 18, 1, 0, 0, True)
    s = p.Scene(0, 0, 0, 5, 0, 15, (person,))
    coasting, braking = (skills[0].solve(s) for skills in (p.PACED_SKILLS, p.OUTLOOK_SKILLS))
    assert braking.acceleration == coasting.acceleration == 0
    x, y = p.rollout(s, [coasting, braking])
    np.testing.assert_allclose(x[0, :2], x[1, :2])
    np.testing.assert_allclose(y[0], y[1])
    assert np.all(np.diff(x[1]) >= 0) and x[1, -1] <= 18 - p.STOP_BUFFER
    assert x[0, -1] > 18 and braking.stop_at == 11
    s = replace(s, v=14)
    # No clipping to a fictitious stop when braking distance is insufficient.
    assert p.rollout(s, [p.OUTLOOK_SKILLS[0].solve(s)])[0][0, -1] > 18


@pytest.mark.parametrize("speed", [0, 4, 15])
def test_finish_time_monotonic(api, speed):
    _, forecast, _ = api
    assert forecast.travel_time(0, speed, 15) == 0
    assert forecast.travel_time(100, speed, 15) > forecast.travel_time(50, speed, 15)
    assert forecast.travel_time(100, speed, 15) >= 100 / 15


def test_return_margin_and_observed_release(api):
    p, out, _ = api
    other = p.Track("rear", -7, 0, 12)
    person = p.Track("person", 20, -1.35, 0, 1.5, True)
    scene = p.Scene(0, 0, -3.5, 5, 0, 14, (other, person))

    def estimate(s):
        plans = tuple(skill.solve(s) for skill in p.OUTLOOK_SKILLS)
        return out.project(
            s,
            p.assess(s, None, "pass", plans),
            p.ENTRY_INTERVAL,
            p.CROSSING_EDGE,
            p.FRONT_CLEARANCE,
            175,
        )

    result = estimate(scene)
    assert result.return_gap_m < 0
    assert result.release_s == pytest.approx(3.25)
    assert len(result.finish_s) == 3
    assert estimate(replace(scene, tracks=(replace(other, x=-60), person))).return_gap_m > 0
    assert estimate(replace(scene, tracks=(replace(person, vy=0),))).release_s is None
    assert estimate(replace(scene, tracks=(other,))) is None


@pytest.mark.parametrize("mode", ["tree", "replan", "interactive"])
def test_crossing_priority_for_all_selectors(api, mode):
    p, _, _ = api
    w = np.zeros(p.basis(np.zeros((1, len(p.FEATURES)))).shape[1])
    sel = p.RecoverySelector(
        mode, w, mission=(175, 20), matched=True, anticipate=mode == "interactive"
    )
    s = p.Scene(0, 0, 0, 13, 0, 14, (p.Track("walker", 12, -1, 0, 1, True),))
    sel.submit(s)
    d = sel.commit(s)
    assert d.reason == "crossing" and d.plan.name == "yield"
    assert not d.outlook or not d.outlook.switched


def test_paired_schedule_and_held_out_seeds(api):
    from study_consequences import DEVELOPMENT, MODES, NEW, cases

    old = {s for road in DEVELOPMENT for _, _, s, _ in cases(road)}
    for road in NEW:
        rows = list(cases(road))
        assert len(set(rows)) == len(rows) == 36 * len(MODES)
        counts = Counter((kind, profile, mode) for kind, profile, _, mode in rows)
        assert set(counts.values()) == {3}
        seeds = {seed for _, _, seed, _ in rows}
        assert len(seeds) == 36 and not seeds & old
        old.update(seeds)


@pytest.mark.parametrize("kind", ["turn", "hesitate", "median", "pause", "normal", "reverse"])
def test_scenario_change_has_no_preview(api, kind):
    from study_consequences import Crossing

    _, _, driver = api
    trial = driver.Trial.generate("mixed", 831006)
    walk = Crossing(trial, kind, driver.DT)
    assert walk.traffic(walk.start - driver.DT) == trial.traffic(walk.start - driver.DT)
    y = [walk.traffic(i * driver.DT)[walk.index].y for i in range(600)]
    assert max(abs(np.diff(y))) <= trial.walk * driver.DT + 1e-8
    assert y[-1] == (-6.4 if kind in ("turn", "reverse") else 3.5)


def test_offline_driver_replay_rejects_modified_data(api):
    from analyze_consequences import audit
    from avlite_coordination_demo.scenarios.recovery_traffic import Traffic
    from study_consequences import Crossing

    _, _, driver = api
    seed = 831012
    run = Crossing(driver.Trial.generate("mixed", seed), "turn", driver.DT)
    traffic = Traffic(run, "following")
    trace = []
    result = driver.drive(
        traffic,
        "tree",
        None,
        driver.BasicRoad(traffic),
        trace=trace,
        matched=True,
        observe_until=30,
    )
    key = ("town04-22", "turn", "following", seed, "tree")
    record = dict(
        course=key[0],
        kind=key[1],
        profile=key[2],
        seed=seed,
        mode=key[4],
        result=result,
        ego_inputs=traffic.inputs,
        trace=trace,
        refinements=[],
    )
    assert audit(record, key)["reason"] == result["reason"]
    with pytest.raises(ValueError, match="Invalid trial"):
        audit({**record, "seed": seed + 1}, key)
    trace[-1]["tracks"][0] = {**trace[-1]["tracks"][0], "x": 9999}
    with pytest.raises(ValueError, match="Driver mismatch"):
        audit(record, key)


def test_missed_deadlines_and_failed_runs_are_counted(api):
    from analyze_consequences import stats

    base = dict(sensor=0, projected=0, overrides=0, requests=0, applied=0, corrections=0, delayed=0)
    result = stats(
        [
            dict(**base, reason="late", time=22, margin=1.2),
            dict(**base, reason="contact", time=3, margin=None),
        ]
    )
    assert result["n"] == 2 and result["mean_capped_s"] == 26
    assert result["contact"] == result["late"] == result["short"] == result["no_entry"] == 1


def test_empty_snapshot_is_refreshed_before_accepting_a_dedicated_world(api):
    from types import SimpleNamespace

    from avlite_coordination_demo.scenarios.recovery_carla import check_participants

    objects = []

    def tick(timeout):
        objects.append(SimpleNamespace(id=287, type_id="vehicle.audi.a2"))
        return 42

    world = SimpleNamespace(
        get_actors=lambda: objects,
        tick=tick,
        get_snapshot=lambda: SimpleNamespace(frame=42),
        get_settings=lambda: SimpleNamespace(synchronous_mode=True),
    )
    with pytest.raises(RuntimeError, match="287"):
        check_participants(world, refresh=True)
    assert check_participants(world, [287]) == {287: "vehicle.audi.a2"}
    with pytest.raises(RuntimeError, match="missing"):
        check_participants(world, [287, 288])
    assert len(objects) == 1


def test_async_snapshot_does_not_tick_and_rejects_stale_frames(api):
    from types import SimpleNamespace

    from avlite_coordination_demo.scenarios.recovery_carla import check_participants

    world = SimpleNamespace(
        get_actors=lambda: [],
        wait_for_tick=lambda timeout: SimpleNamespace(frame=7),
        get_snapshot=lambda: SimpleNamespace(frame=0),
        get_settings=lambda: SimpleNamespace(synchronous_mode=False),
    )
    with pytest.raises(RuntimeError, match="fresh"):
        check_participants(world, refresh=True)
    world.get_snapshot = lambda: SimpleNamespace(frame=7)
    assert check_participants(world, refresh=True) == {}


def test_collision_journal_preserves_external_actor_id(api):
    from types import SimpleNamespace

    from avlite_coordination_demo.scenarios.recovery_carla import Road

    world = SimpleNamespace(collisions=[], contact=False)
    event = SimpleNamespace(
        frame=1458,
        actor=SimpleNamespace(id=292),
        other_actor=SimpleNamespace(id=287, type_id="vehicle.audi.a2"),
    )
    Road.hit(world, event)
    assert world.contact
    assert world.collisions == [dict(frame=1458, ego=292, other=287, type="vehicle.audi.a2")]


def test_deadline_matrix_is_paired_and_distinct(api):
    from study_crossing_deadlines import DEADLINES, ROADS, cases

    rows = [item for course in ROADS for item in cases(course)]
    assert len(rows) == len(set(rows)) == 192
    assert len({seed for seed, *_ in rows}) == 24
    assert all(20 <= deadline <= 30 for deadline in DEADLINES)
    assert set(
        Counter((seed, profile, deadline) for seed, profile, _, deadline in rows).values()
    ) == {2}
    assert set(Counter((seed, kind) for seed, _, kind, _ in rows).values()) == {4}


@pytest.mark.parametrize("deadline", [0, -1, float("nan"), float("inf"), 31])
def test_reject_invalid_deadlines(api, deadline):
    _, _, driver = api
    with pytest.raises(ValueError):
        driver.drive(None, "tree", None, None, deadline=deadline, observe_until=30)


def test_deadline_used_by_selector_and_finish_check(api, monkeypatch):
    _, _, driver = api
    original = driver.RecoverySelector
    seen = []

    def observe(*args, **kwargs):
        seen.append(kwargs["mission"])
        return original(*args, **kwargs)

    monkeypatch.setattr(driver, "RecoverySelector", observe)
    trial = driver.Trial.generate("pass", 841001)

    def run(deadline):
        return driver.drive(
            trial, "tree", None, driver.BasicRoad(trial), deadline=deadline, observe_until=30
        )

    ref = run(30)
    assert ref["reason"] == "complete"
    assert run(ref["time"])["reason"] == "complete"
    assert run(ref["time"] - 0.05)["reason"] == "late"
    assert seen == [(driver.GOAL, t) for t in [30, ref["time"], ref["time"] - 0.05]]


def crossing_decision(p):
    walker = p.Track("person", 15, 1.5, 0, 1.5, True)
    old = p.Scene(0, 0, 0, 7, 0, 14, (walker,))
    clear = replace(old, stamp=0.15, x=1, tracks=(replace(walker, y=1.725),))
    decision = p.Decision(p.YieldPlanner().solve(old), "crossing", (), (), (True, False, True))
    return old, clear, decision


def test_updated_release_keeps_entry_guard(api):
    p, _, _ = api
    old, clear, decision = crossing_decision(p)
    assert p.release_acceleration(clear, old, decision.plan) == -5
    assert p.entry_acceleration(old, old, decision) == -5
    near = replace(clear, x=4)
    request = p.entry_acceleration(near, old, decision)
    assert request == 2.4
    guard = p.CrossingGuard(0.05)
    guard.limit(old, -5)
    assert guard.limit(near, request) < 0
    assert guard.deadlines["person"][1] == pytest.approx(near.stamp + 1.25)


@pytest.mark.parametrize(
    "case",
    [
        "absent",
        "different",
        "reversal",
        "stationary",
        "second",
        "car",
        "occupied",
        "expired",
        "lateral",
        "lane",
        "forbidden",
        "brake",
        "yield",
    ],
)
def test_updated_release_requires_observed_exit_and_clear_path(api, case):
    p, _, _ = api
    old, clear, decision = crossing_decision(p)
    person = clear.tracks[0]
    variants = {
        "absent": (),
        "different": (replace(person, key="new"),),
        "reversal": (replace(person, vy=-1),),
        "stationary": (replace(person, vy=0),),
        "second": (person, replace(person, key="other")),
        "car": (person, p.Track("lead", 12, 0, 1)),
        "occupied": (replace(person, y=1.64),),
    }
    if case in variants:
        clear = replace(clear, tracks=variants[case])
    elif case == "expired":
        clear = replace(clear, stamp=0.4)
    elif case == "lateral":
        clear = replace(clear, vy=1.5)
    elif case == "lane":
        clear = replace(clear, y=-3.5)
    elif case == "forbidden":
        decision = replace(decision, allowed=(False, False, True))
    else:
        decision = replace(decision, reason=case)
    assert p.entry_acceleration(clear, old, decision) == -5


def test_trim_braking_only_after_reaching_pace(api):
    p, _, _ = api
    old, _, decision = crossing_decision(p)
    walker = replace(old.tracks[0], x=30, y=-1)
    old = replace(old, y=-3, tracks=(walker,))
    held = replace(decision.plan, name="home", acceleration=-0.2, speed=5.0)
    decision = replace(decision, plan=held, reason="interactive")
    current = replace(old, stamp=0.2, v=4.8, x=1, tracks=(replace(walker, y=-0.7),))
    assert p.entry_acceleration(current, old, decision) == 0
    for scene in (
        replace(current, v=5.1),
        replace(current, x=19),
        replace(current, y=0),
        replace(current, tracks=(replace(walker, vy=-1),)),
        replace(current, tracks=(replace(walker, y=-3.2),)),
    ):
        assert p.entry_acceleration(scene, old, decision) == -0.2
    braking = replace(decision, plan=replace(held, acceleration=-0.8))
    assert p.entry_acceleration(current, old, braking) == -0.8


def test_updated_entry_only_in_matched_forecast(api):
    _, _, study = api
    with pytest.raises(ValueError, match="matched forecast"):
        study.drive(None, "tree", None, None, adaptive_entry=True)
