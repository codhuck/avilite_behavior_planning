"""Coverage of the simulation-only maneuver selector and common replay harness."""

import importlib
import importlib.util
import json
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture(scope="module")
def modules():
    path = Path(__file__).parents[1] / "tools/_bootstrap.py"
    spec = importlib.util.spec_from_file_location("recovery_bootstrap", path)
    boot = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(boot)
    plugin = boot.load_plugin().__name__
    return tuple(
        importlib.import_module(plugin + mod)
        for mod in (".planning.recovery_choice", ".scenarios.recovery_study")
    )


def example(p):
    return p.Scene(0.0, 0.0, 0.0, 14.0, 0.0, 14.0, (p.Track("lead", 40.0, 0.0, 6.0),))


def test_unknown_clock_and_reset(modules):
    p, _ = modules
    s = example(p)
    sel = p.RecoverySelector("tree")
    for bad in [replace(s, v=np.nan), replace(s, tracks=s.tracks * 2), replace(s, tracks=None)]:
        with pytest.raises(ValueError):
            sel.submit(bad)
    sel.submit(s)
    with pytest.raises(RuntimeError):
        sel.submit(s)
    with pytest.raises(ValueError):
        sel.commit(replace(s, x=2.0))
    sel.submit(s)
    with pytest.raises(ValueError):
        sel.commit(replace(s, stamp=0.17))
    sel.submit(s)
    sel.commit(s)
    with pytest.raises(ValueError):
        sel.submit(s)


def test_fresh_actor_rechecks_boundary(modules):
    p, _ = modules
    s = example(p)
    with ThreadPoolExecutor(3) as pool:
        sel = p.RecoverySelector("tree", pool=pool)
        sel.submit(s)
        fresh = replace(
            s, stamp=0.1, x=1.4, tracks=(p.Track("person", 18.0, -1.0, 0.0, 1.0, True),)
        )
        d = sel.commit(fresh, wait=True)
        assert (d.plan.name, d.plan.stamp, d.reason) == ("yield", 0.1, "crossing")


def test_pending_does_not_block_and_failures_cleanup(modules):
    p, _ = modules

    class Pool:
        def submit(self, *args):
            return Future()

    s = example(p)
    sel = p.RecoverySelector("replan", pool=Pool())
    sel.submit(s)
    jobs = sel.jobs
    assert sel.commit(s) is None
    jobs[0].set_exception(ValueError("worker"))
    with pytest.raises(ValueError, match="worker"):
        sel.commit(s, wait=True)
    assert jobs[1].cancelled() and jobs[2].cancelled() and not sel.pending


def test_intent_is_history_only(modules):
    p, _ = modules
    s = example(p)
    t = replace(s, stamp=0.4, tracks=(p.Track("lead", 42.0, -0.4, 4.8, -1.0),))
    assert p.intent(t, s)["lead"] == pytest.approx((-3.0, -1.0))
    assert p.intent(t, s, False)["lead"] == (0.0, 0.0)
    assert p.intent(replace(t, stamp=5.0), s)["lead"][0] == 0.0


def test_forecast_and_rear_conflict(modules):
    p, _ = modules
    s = example(p)
    a = p.assess(s, None, "home", tuple(k.solve(s) for k in p.SKILLS))
    rear = replace(s, tracks=s.tracks + (p.Track("rear", -16.0, -3.5, 21.0),))
    b = p.assess(rear, None, "home", tuple(k.solve(rear) for k in p.SKILLS))
    assert a.allowed[1] and not b.allowed[1]
    assert b.reserve[1] < a.reserve[1]
    assert np.all(np.diff(a.x, axis=1) >= -1e-8)
    assert a.x[2, -1] == pytest.approx(14**2 / 10)


def test_model_shapes(modules):
    p, api = modules
    model, rows = api.fit(40)
    assert rows.shape == (model["contexts"] * 3, len(p.FEATURES) + 1)
    assert np.isfinite(rows).all()
    for bad in [None, np.nan, [1.0], np.full_like(model["weights"], np.inf)]:
        with pytest.raises(ValueError):
            p.RecoverySelector("learned", bad)


@pytest.mark.parametrize(
    "family", ["pass", "rear", "brake", "merge", "crosswalk", "queue", "double", "mixed", "pinch"]
)
def test_replay_identical_with_workers(modules, family):
    p, api = modules
    tr = api.Trial.generate(family, 16045)
    assert tr.digest() == api.Trial.generate(family, 16045).digest()
    weights = np.zeros(p.basis(np.zeros((1, len(p.FEATURES)))).shape[1])
    trace1, trace2 = [], []
    with ThreadPoolExecutor(3) as pool:
        for workers, trace in [(None, trace1), (pool, trace2)]:
            out = api.drive(tr, "recovery", weights, api.BasicRoad(tr), workers, trace)
            assert len(trace) == out["decisions"]
            assert all(len(row["predictions"]) == 3 for row in trace)
    assert trace1 == trace2


def test_swept_interval(modules):
    p, api = modules
    s = example(p)

    def state(x):
        return replace(s, tracks=(p.Track("car", x, 0.0, 1.0),))

    assert api.separation(state(6.0), state(-6.0)) <= 0
    assert api.separation(state(6.0), state(7.0)) > 0


def test_pedestrian_near_edge_before_first_step(modules):
    p, _ = modules
    scene = replace(example(p), v=15.0, tracks=(p.Track("walker", 39.0, -6.4, 0.0, 0.0, True),))
    for mode in p.MODES:
        policy = p.RecoverySelector(
            mode, np.zeros(p.basis(np.zeros((1, len(p.FEATURES)))).shape[1])
        )
        policy.submit(scene)
        d = policy.commit(scene)
        assert d.plan.name == "yield" and d.reason == "crossing"
        clear = replace(scene, stamp=0.4, tracks=(p.Track("walker", 39.0, 3.5, 0.0, 0.0, True),))
        policy.submit(clear)
        assert policy.commit(clear).plan.name == "home"


def test_lagging_vehicle_cannot_keep_passing_mode(modules):
    p, _ = modules
    scene = replace(example(p), y=-3.5, tracks=(p.Track("lagging", -22.0, -3.5, 2.0),))
    weights = np.zeros(p.basis(np.zeros((1, len(p.FEATURES)))).shape[1])
    weights[1 + p.FEATURES.index("pass")] = 1e3
    policy = p.RecoverySelector("recovery", weights)
    policy.active = "pass"
    policy.submit(scene)
    d = policy.commit(scene)
    assert not d.allowed[1] and d.plan.name == "home"
    a = p.assess(scene, None, "pass", tuple(k.solve(scene) for k in p.SKILLS))
    assert np.all(a.features[:, p.FEATURES.index("closure")] == 0)


def test_obstructed_return_cannot_be_forced(modules):
    p, _ = modules
    scene = replace(example(p), y=-3.5, tracks=(p.Track("parallel", 0.1, 0.0, 14.0),))
    policy = p.RecoverySelector("replan")
    policy.active = "pass"
    policy.submit(scene)
    d = policy.commit(scene)
    assert not d.allowed[0] and d.plan.name == "pass"


def test_fast_rear_beyond_forecast_still_blocks_new_pass(modules):
    p, _ = modules
    scene = replace(
        example(p), tracks=(p.Track("lead", 38.0, 0.0, 5.0), p.Track("rear", -39.0, -3.5, 20.0))
    )
    policy = p.RecoverySelector("tree")
    policy.submit(scene)
    d = policy.commit(scene)
    assert not d.allowed[1] and d.plan.name != "pass"
    clear = replace(scene, stamp=1.0, tracks=(scene.tracks[0], p.Track("rear", -39.0, -3.5, 13.0)))
    policy.submit(clear)
    assert policy.commit(clear).allowed[1]


def decide(p, scene, mode="opportunity", mission=(175.0, 20.0)):
    policy = p.RecoverySelector(
        mode, np.zeros(p.basis(np.zeros((1, len(p.FEATURES)))).shape[1]), mission=mission
    )
    policy.submit(scene)
    return policy.commit(scene)


def test_gap_time_changes_under_equal_initial_geometry(modules):
    p, api = modules
    windows = []
    for family in api.WINDOWS:
        tr = api.Trial.generate(family, 50900)
        s = api.BasicRoad(tr).observe(0.0, tr)
        # The nominal rear-time limit can be isolated while the lead is
        # far enough ahead that following does not require deceleration.
        s = replace(
            s,
            v=14.0,
            cruise=14.0,
            tracks=(
                p.Track("leader", 52.0, 0.0, 11.0),
                replace(s.tracks[1], vx=14.0 + (tr.lag - 5.6) / api.WINDOWS[family]),
            ),
        )
        policy = p.RecoverySelector(
            "opportunity", np.zeros(p.basis(np.zeros((1, len(p.FEATURES)))).shape[1])
        )
        policy.previous = replace(s, stamp=-0.4)
        policy.submit(s)
        windows.append((s, policy.commit(s).opportunity))
    assert len({(s.v, s.tracks[0], s.tracks[1].x) for s, _ in windows}) == 1
    for (_, w), expected in zip(windows, api.WINDOWS.values(), strict=True):
        assert w.rear_budget_s == pytest.approx(expected)
        assert len(w.starts) == 7
    assert windows[0][1].first_loss_s < windows[1][1].first_loss_s
    assert windows[0][1].first_loss_s == pytest.approx(0.8)


def test_wait_cost_and_censored_end(modules):
    p, _ = modules
    open_scene = replace(example(p), v=6.0, tracks=(p.Track("slow", 14.0, 0.0, 5.0),))
    d = decide(p, open_scene)
    assert d.opportunity.wait_cost_s > 0
    assert d.opportunity.first_loss_s is None
    assert d.opportunity.next_open_s == 0.0
    assert d.opportunity.progress_gain_m > 0.0
    assert d.allowed[1]


def test_gap_veto_beats_learned_preference(modules):
    p, _ = modules
    scene = replace(
        example(p), tracks=(p.Track("lead", 48.0, 0.0, 7.0), p.Track("rear", -32.0, -3.5, 18.0))
    )
    weights = np.zeros(p.basis(np.zeros((1, len(p.FEATURES)))).shape[1])
    weights[1 + p.FEATURES.index("pass")] = 1000
    policy = p.RecoverySelector("opportunity", weights)
    policy.submit(scene)
    d = policy.commit(scene)
    assert d.opportunity.rear_budget_s < d.opportunity.return_eta_s - 1.2
    assert not d.allowed[1] and d.plan.name != "pass"


def test_late_pass_depends_on_mission(modules):
    p, _ = modules
    s = replace(
        example(p), stamp=16.0, x=150.0, v=8.0, tracks=(p.Track("leader", 166.0, 0.0, 8.0),)
    )
    late = decide(p, s)
    early = decide(p, s, mission=(175.0, 40.0))
    assert late.opportunity.late_return and late.opportunity.adjustment < 0
    assert not early.opportunity.late_return
    assert late.opportunity.starts == early.opportunity.starts
    with pytest.raises(ValueError):
        p.RecoverySelector("replan", mission=(np.nan, 20.0))


def test_worker_and_serial_opportunity_agree(modules):
    p, api = modules
    t = api.Trial.generate("pinch", 50847)
    weights = np.zeros(p.basis(np.zeros((1, len(p.FEATURES)))).shape[1])
    a, b = [], []
    with ThreadPoolExecutor(3) as pool:
        api.drive(t, "opportunity", weights, api.BasicRoad(t), None, a)
        api.drive(t, "opportunity", weights, api.BasicRoad(t), pool, b)
    assert a == b and any(x["opportunity"] for x in a)


def test_paired_triplets_are_one_randomization_unit():
    path = Path(__file__).parents[1] / "tools/analyze_recovery.py"
    spec = importlib.util.spec_from_file_location("study_analysis", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    differences = np.ones((3, 2), dtype=int)
    assert module.paired(differences)["p"] == 0.03125
    assert module.paired(differences, blocks=[[0, 1, 2]])["p"] == 0.5


@pytest.mark.parametrize("mode", ["tree", "replan", "recovery", "mission_only", "opportunity"])
def test_rear_gap_requires_observed_speed_stability(modules, mode):
    p, _ = modules
    s = example(p)
    s = replace(s, tracks=(*s.tracks, p.Track("rear", -39.0, -3.5, 16.0)))
    assert not decide(p, s, mode).allowed[1]
    now = replace(
        s, stamp=0.4, x=5.6, tracks=(replace(s.tracks[0], x=42.4), replace(s.tracks[1], x=-32.6))
    )
    weights = np.zeros(p.basis(np.zeros((1, len(p.FEATURES)))).shape[1])

    def admitted(previous):
        policy = p.RecoverySelector(mode, weights)
        policy.previous = previous
        policy.submit(now)
        return policy.commit(now).allowed[1]

    assert admitted(s)
    assert not admitted(replace(s, v=15.0))
    assert not admitted(example(p))
    assert not admitted(replace(s, stamp=-0.4))


def test_rear_gap_check_does_not_block_car_already_passing(modules):
    p, _ = modules
    s = replace(
        example(p),
        y=-3.5,
        tracks=(p.Track("lead", 1.0, 0.0, 6.0), p.Track("rear", -39.0, -3.5, 16.0)),
    )
    policy = p.RecoverySelector("replan")
    policy.active = "pass"
    policy.submit(s)
    assert policy.commit(s).allowed[1]


def test_deceleration_can_close_all_three_gaps_at_the_same_time(modules):
    p, api = modules
    for family in api.WINDOWS:
        trial = api.Trial.generate(family, 50900)
        world = api.BasicRoad(trial)
        scene = world.observe(0.0, trial)
        window = decide(p, scene).opportunity
        assert window.starts == (False, True, False, False, False, False, False)
        assert window.next_open_s == pytest.approx(0.4)
        for j in range(1, 7):
            acc = p.SKILLS[0].solve(scene).acceleration
            for k in range(8):
                world.step(0.0, acc, ((j - 1) * 8 + k + 1) * api.DT, trial)
            replay = p.RecoverySelector("replan")
            replay.previous = scene
            scene = world.observe(j * 0.4, trial)
            replay.submit(scene)
            assert replay.commit(scene).allowed[1] == window.starts[j]


def test_wait_ablation_keeps_same_admission_checks(modules):
    p, _ = modules
    scene = replace(example(p), v=6.0, tracks=(p.Track("slow", 14.0, 0.0, 5.0),))
    a, b = decide(p, scene), decide(p, scene, mode="no_wait_cost")
    assert a.allowed == b.allowed
    assert a.opportunity.starts == b.opportunity.starts
    assert a.opportunity.wait_cost_s == b.opportunity.wait_cost_s > 0
    assert a.scores[1] > b.scores[1]


@pytest.mark.parametrize("mode", ["opportunity", "no_wait_cost"])
def test_clear_leader_before_rejoining(modules, mode):
    p, api = modules
    trial = api.Trial.generate("window_medium", 200999)
    world = api.BasicRoad(trial)
    prior = world.observe(0.0, trial)
    for k in range(8):
        world.step(0.0, 0.0, (k + 1) * api.DT, trial)
    scene = world.observe(0.4, trial)
    policy = p.RecoverySelector(mode, np.zeros(p.basis(np.zeros((1, len(p.FEATURES)))).shape[1]))
    policy.previous = prior
    policy.submit(scene)
    d = policy.commit(scene)
    assert d.opportunity.starts[0]
    assert d.opportunity.return_eta_s - 1.2 > d.opportunity.rear_budget_s
    assert not d.allowed[1] and d.plan.name != "pass"


@pytest.fixture(scope="module")
def reactive(modules):
    p, _ = modules
    return importlib.import_module(p.__package__.split(".")[0] + ".scenarios.recovery_traffic")


def test_reactive_tail_uses_delayed_observations_only(modules, reactive):
    p, api = modules
    tr = api.Trial.generate("mixed", 210700)
    a, b = [reactive.Traffic(tr, "following") for _ in range(2)]
    with pytest.raises(ValueError):
        a.traffic(0.4)
    for i in range(20):
        for road, v in [(a, tr.speed), (b, max(tr.speed - i * api.DT * 5, 0))]:
            s = p.Scene(i * api.DT, i * api.DT * tr.speed, 0, v, 0, tr.speed, road.current)
            road.advance(s)
        if i <= a.delay:
            assert a.current == b.current
    assert b.current[-1].vx < a.current[-1].vx
    assert a.current[0] == b.current[0] and a.current[2] == b.current[2]
    assert a.digest.hexdigest() != b.digest.hexdigest()
    with pytest.raises(ValueError):
        reactive.Traffic(api.Trial.generate("rear", 1001), "following")


@pytest.mark.parametrize("profile", ["responsive", "following"])
def test_driver_replay_and_tamper_detection(modules, reactive, profile, monkeypatch):
    p, api = modules
    root = Path(__file__).parents[1]
    monkeypatch.syspath_prepend(str(root / "tools"))
    audit = importlib.import_module("analyze_recovery")
    tr = api.Trial.generate("mixed", 210701)
    road = reactive.Traffic(tr, profile)
    world = api.BasicRoad(road)
    trace = []
    result = api.drive(road, "replan", None, world, trace=trace)
    result["traffic_sha"] = tr.digest()
    record = dict(result=result, trace=trace, ego_inputs=road.inputs)
    audit.audit_drivers(record, profile)
    assert result["background_gap"] > 0 and 0 <= result["background_brake"] <= 6.0
    trace[1]["tracks"][1]["x"] += 0.1
    with pytest.raises(ValueError, match="replay mismatch"):
        audit.audit_drivers(record, profile)


def test_rolling_pass_limits_acceleration_while_still_behind(modules):
    p, _ = modules
    s = replace(example(p), v=1.0, tracks=(p.Track("vehicle", 7.3, 0.0, 1.0),))
    new = p.APPROACH_SKILLS[1].solve(s)
    assert 0 < new.acceleration < p.SKILLS[1].solve(s).acceleration
    assert new.speed < p.SKILLS[1].solve(s).speed


@pytest.mark.parametrize("vy", [0.0, 1.15, -1.2])
def test_crossing_veto_overrides_interactive_pass(modules, vy):
    p, _ = modules
    s = replace(example(p), tracks=(p.Track("person", 17.0, -1.0, 0.0, vy, True),))
    d = decide(p, s, mode="interactive")
    assert d.reason == "crossing" and d.plan.name == "yield"
    assert d.plan.acceleration < 0


def test_interactive_serial_and_workers_match(modules, reactive):
    p, api = modules
    tr = api.Trial.generate("mixed", 210708)
    weights = np.zeros(p.basis(np.zeros((1, len(p.FEATURES)))).shape[1])
    runs = []
    with ThreadPoolExecutor(3) as pool:
        for workers in [None, pool]:
            traffic = reactive.Traffic(tr, "following")
            trace = []
            api.drive(traffic, "interactive", weights, api.BasicRoad(traffic), workers, trace)
            runs.append((trace, traffic.metrics()))
    assert runs[0] == runs[1]
    assert runs[0][1]["response_updates"] > 0


@pytest.mark.parametrize("seed,stops", [(250742, False), (250750, False), (250809, True)])
def test_rejoin_at_crossing_stays_in_bounds(modules, seed, stops):
    _, api = modules
    path = Path(__file__).parents[1] / "models/recovery_choice/model.json"
    weights = np.asarray(json.loads(path.read_text())["weights"])
    trial = api.Trial.generate("mixed", seed)
    result = api.drive(trial, "interactive", weights, api.BasicRoad(trial))
    assert (result["stopped"] > 0) == stops
    assert result["min_gap"] > 0
    assert result["entries"] == result["returns"] == 1
    assert result["reason"] == "complete"


def test_adjacent_driver_sees_lateral_approach(modules, reactive):
    p, api = modules
    tr = api.Trial.generate("mixed", 210702)
    traffic = reactive.Traffic(tr, "responsive")
    rear = traffic.current[1]
    ego = p.Track("ego", rear.x + 12, -1, tr.speed)
    straight = traffic.respond(rear, (rear,), ego)
    merging = traffic.respond(rear, (rear,), replace(ego, vy=-1.3))
    assert straight.vx == rear.vx
    assert 0 < rear.vx - merging.vx <= 6 * api.DT + 1e-9
    assert traffic.reactions == 1


def test_background_contact_between_two_frames(modules, reactive):
    p, _ = modules
    car = p.Track("rear", 0.0, -3.5, 15)
    walker = p.Track("pedestrian", 0.0, -5.0, 0.0, 1.5, True)
    after = replace(walker, y=-2.0)
    assert reactive.clearance(car, walker, car, walker) > 0
    assert reactive.clearance(car, after, car, after) > 0
    assert reactive.clearance(car, after, car, walker) <= 0


@pytest.fixture(scope="module")
def carla_course(modules):
    _, api = modules
    return importlib.import_module(api.__package__ + ".recovery_carla")


def fake_map(scale=1.0, problem=None):
    from types import SimpleNamespace as Obj

    def waypoint(road, lane, s):
        left = Obj(
            road_id=road, lane_id=lane + 1, lane_width=3.5, lane_type="Driving", is_junction=False
        )
        wp = Obj(
            road_id=road,
            lane_id=lane,
            lane_width=3.5,
            lane_type="Driving",
            is_junction=False,
            s=s,
            left_lane_marking=Obj(type="Broken"),
            get_left_lane=lambda: left,
            transform=Obj(location=Obj(x=scale * (s - 2), y=0, z=1), rotation=Obj(yaw=0, pitch=0)),
        )
        if s == 100:
            if problem == "missing":
                return None
            if problem == "gap":
                wp.transform.location.x += 10
            if problem == "junction":
                wp.is_junction = True
            if problem == "width":
                left.lane_width = 2.8
            if problem == "wrong_lane":
                left.lane_id = 1
            if problem == "marking":
                wp.left_lane_marking.type = "Solid"
        return wp

    return Obj(get_waypoint_xodr=waypoint)


def test_lane_distance_independent_of_reference_station(carla_course):
    api = carla_course
    grid, xyz, _, _ = api.lane_reference(fake_map(1.08), "town03-67")
    np.testing.assert_allclose(xyz[:, 0], grid - 2)
    assert xyz[450, 0] - xyz[100, 0] == pytest.approx(175)
    _, old, _, _ = api.lane_reference(fake_map(1.08), "legacy")
    assert old[450, 0] - old[100, 0] == pytest.approx(175 * 1.08)


@pytest.mark.parametrize("issue", ["gap", "missing", "wrong_lane", "width", "junction", "marking"])
def test_invalid_road_is_rejected(carla_course, issue):
    with pytest.raises(ValueError):
        carla_course.lane_reference(fake_map(problem=issue), "town03-67")


def test_short_lane_cannot_support_actor_runout(carla_course):
    with pytest.raises(ValueError, match="Insufficient runout"):
        carla_course.lane_reference(fake_map(0.9), "town03-67")


def test_vehicle_exits_the_carla_course_only_once(carla_course, modules):
    from types import SimpleNamespace as Obj

    p, _ = modules
    cmd = Obj(ApplyVehicleControl=lambda *_: "ego", DestroyActor=lambda actor: ("exit", actor))
    road = carla_course.Road.__new__(carla_course.Road)
    road.c = Obj(
        api=Obj(command=cmd, VehicleControl=lambda **_: None),
        pitch=np.zeros(20),
        yaw=np.zeros(20),
        exit_at=220.0,
    )
    road.index = 10
    road.tracker = None
    road.ego = Obj(id=1)
    car = Obj(id=2)
    road.others = [car]
    road.actors = [road.ego, car]
    log = []
    road.advance = log.extend
    trial = Obj(traffic=lambda t: (p.Track("rear", 220.0 + t, -3.5, 20.0),))
    for t in (0.0, 0.05):
        road.step(0, 0, t, trial)
    assert log == ["ego", ("exit", 2), "ego"]
    assert road.actors == [road.ego]


def test_course_comparison_groups_repeated_seeds(tmp_path, monkeypatch):
    import csv

    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "tools"))
    compare = importlib.import_module("analyze_courses").compare
    modes = ["opportunity", "replan", "interactive"]
    for course in ("north", "south"):
        out = tmp_path / f"{course}_script"
        out.mkdir()
        meta = dict(course=course, reference_sha=course, server="test", map="map", map_sha="hash")
        protocol = dict(
            course=meta,
            traffic="script",
            backend="carla",
            families=["mixed"],
            count=2,
            modes=modes,
            timeout=20,
        )
        (out / "protocol.json").write_text(json.dumps(protocol))
        records = []
        for seed in (10, 11):
            for mode in modes:
                success = int(mode == "interactive")
                row = dict(
                    family="mixed",
                    seed=seed,
                    mode=mode,
                    course=course,
                    success=success,
                    reason="complete" if success else "timeout",
                    decisions=1,
                    traffic_sha=str(seed),
                    time=1,
                    changes=0,
                    moving=0,
                    aborts=0,
                    sensor=0,
                    overlap=0,
                    p95_ms=1,
                )
                trace = [dict(t=0, v=15, tracks=[], action="pass")]
                (out / f"mixed-{seed}-{mode}.json").write_text(
                    json.dumps(dict(result=row, trace=trace))
                )
                records.append(row)
        with (out / "runs.csv").open("w") as f:
            writer = csv.DictWriter(f, fieldnames=records[0])
            writer.writeheader()
            writer.writerows(records)
    assert compare(tmp_path, ["north", "south"], ["script"]) == 12
    with (tmp_path / "paired.csv").open() as f:
        for comparison in csv.DictReader(f):
            assert int(comparison["wins"]) == 4
            assert float(comparison["p"]) == 0.5
    protocol["course"]["course"] = "north"
    (out / "protocol.json").write_text(json.dumps(protocol))
    with pytest.raises(ValueError, match="Unexpected protocol"):
        compare(tmp_path, ["north", "south"], ["script"])


@pytest.mark.parametrize("vy,edge", [(1.3, 1.65), (-1.3, -5.15)])
def test_crossing_pacing_with_room_to_stop(modules, vy, edge):
    p, _ = modules
    walker = p.Track("person", 13, edge - 0.25 * vy, 0, vy, True)
    s = replace(example(p), v=4.8, tracks=(walker,))
    for skill in p.APPROACH_SKILLS[:2]:
        plan = skill.solve(s)
        v = s.v + plan.acceleration * p.STEP
        distance = 0.5 * (s.v + v) * p.STEP
        assert distance + v**2 / 8 + p.STOP_BUFFER <= walker.x + 1e-8
        assert plan.acceleration > 0
    assert not p.crossing_released(s)
    assert p.crossing_cap(s, replace(walker, vx=-2)) < p.crossing_cap(s, walker)
    assert p.crossing_cap(s, replace(walker, vy=vy / 5)) < p.crossing_cap(s, walker)


@pytest.mark.parametrize("vy", [0.0, 0.05, -0.05, -1.1])
def test_walker_pauses_or_reverses_before_release(modules, vy):
    p, _ = modules
    walker = p.Track("person", 13, 1.48, 0, 1.3, True)
    s = replace(example(p), v=4.8, tracks=(walker,))
    policy = p.RecoverySelector(
        "interactive", np.zeros(p.basis(np.zeros((1, len(p.FEATURES)))).shape[1])
    )
    policy.submit(s)
    first = policy.commit(s)
    assert first.plan.name == "home"
    paused = replace(s, x=2.1, v=5.4, stamp=0.4, tracks=(replace(walker, y=1.52, vy=vy),))
    policy.submit(paused)
    decision = policy.commit(paused)
    assert (decision.reason, decision.plan.name) == ("crossing", "yield")


def test_resume_checks_every_walker_and_lead(modules):
    p, _ = modules
    clear = p.Track("first", 12, 2, 0, 1, True)
    s = replace(example(p), v=13, tracks=(clear,))
    planner = p.APPROACH_SKILLS[0]
    assert p.crossing_released(s)
    assert planner.solve(s).acceleration == pytest.approx(2)
    for person in (replace(clear, key="second", vy=-1), replace(clear, key="second", y=0)):
        for pair in ((person, clear), (clear, person)):
            blocked = replace(s, tracks=pair)
            assert not p.crossing_released(blocked)
            assert decide(p, blocked, mode="interactive").reason == "crossing"
    behind_lead = replace(s, tracks=(clear, p.Track("lead", 12, 0, 3)))
    assert planner.solve(behind_lead).acceleration < 0
    assert not p.crossing_released(replace(s, tracks=(replace(clear, vy=0),)))


@pytest.mark.parametrize("remaining", [0.55, 0.7, 1.1, 2.3, 4.5])
def test_crossing_cap_accounts_for_decision_cadence(modules, remaining):
    p, _ = modules
    walker = p.Track("walker", 25, p.CROSSING_EDGE - remaining, 0, 1, True)
    s = replace(example(p), v=6.0, tracks=(walker,))
    v = p.crossing_cap(s, walker)
    horizon = np.ceil(remaining / p.STEP) * p.STEP
    assert p.STOP_BUFFER + v**2 / 8 + v * (horizon - p.STEP + p.REACTION_TIME) == pytest.approx(25)


@pytest.mark.parametrize("side", [-1, 1])
@pytest.mark.parametrize("remaining", [0.2, 0.55, 1.1, 2.3, 4.5])
def test_arrival_window_preserves_stopping_distance(modules, side, remaining):
    p, _ = modules
    edge = p.CROSSING_EDGE if side > 0 else p.LANE - p.CROSSING_EDGE
    walker = p.Track("walker", 20, edge - side * remaining, 0, side, True)
    s = replace(example(p), v=6.0, tracks=(walker,))
    plan = p.APPROACH_SKILLS[0].solve(s)
    assert plan.speed == p.arrival_cap(s, walker)
    v = s.v + p.STEP * plan.acceleration
    travel = (s.v + v) * p.STEP / 2
    reaction = p.REACTION_TIME if remaining > p.STEP else 0
    assert travel + v**2 / 8 + reaction * v + p.STOP_BUFFER <= walker.x + 1e-8
    assert p.arrival_cap(s, replace(walker, vx=-1)) <= plan.speed


def test_cruise_feedback_only_on_clear_exit(modules):
    p, _ = modules
    walker = p.Track("person", -3, 3.5, 0, 0, True)
    s = replace(example(p), v=13.5, tracks=(walker,))
    plan = p.APPROACH_SKILLS[0].solve(s)
    fresh = replace(s, stamp=0.05, v=14.1)
    assert p.release_acceleration(fresh, s, plan) < 0
    for tracks in ((), (walker, p.Track("lead", 20, 0, 0))):
        assert p.release_acceleration(replace(fresh, tracks=tracks), s, plan) == plan.acceleration
    assert p.release_acceleration(fresh, s, p.YieldPlanner().solve(s)) == -5


def test_confirmed_curb_exit_clears_wait_until_reentry(modules):
    p, _ = modules
    walker = p.Track("person", 6, -5.9, 0, -1.3, True)
    s = replace(example(p), tracks=(walker,), v=0.0)
    curb = replace(walker, y=-6.4, vy=0)
    policy = p.RecoverySelector(
        "interactive", np.zeros(p.basis(np.zeros((1, len(p.FEATURES)))).shape[1])
    )

    def step(t, person):
        scene = replace(s, stamp=t, tracks=(person,))
        policy.submit(scene)
        return policy.commit(scene)

    assert step(0, curb).reason == "crossing"
    step(0.4, walker)
    for stamp in (0.8, 1.2, 1.6):
        assert step(stamp, curb).plan.name == "home"
    assert step(2.0, replace(curb, vy=1.4)).reason == "crossing"
    assert step(2.4, curb).reason == "crossing"
    policy.reset()
    assert step(0, curb).reason == "crossing"


@pytest.mark.parametrize("change", ["gap", "missing", "other", "jump", "drift", "near"])
def test_exit_observation_expires(modules, change):
    p, _ = modules
    walker = p.Track("person", 6, -6.4, 0, 0, True)
    prev = replace(example(p), tracks=(walker,), v=0.0)
    now = replace(prev, stamp=0.4)
    if change == "gap":
        now = replace(now, stamp=1)
    elif change == "missing":
        now = replace(now, tracks=())
    elif change == "other":
        now = replace(now, tracks=(replace(walker, key="second"),))
    elif change == "jump":
        now = replace(now, tracks=(replace(walker, x=12),))
    elif change == "drift":
        now = replace(now, tracks=(replace(walker, y=-6.35),))
    else:
        now = replace(now, tracks=(replace(walker, y=-5.4),))
    assert not p.observed_exits(now, prev, {"person"})


@pytest.mark.parametrize("kind", ["normal", "pause", "reverse"])
def test_unexpected_crossing_change(modules, kind, monkeypatch):
    _, api = modules
    root = Path(__file__).parents[1]
    monkeypatch.syspath_prepend(str(root / "tools"))
    from study_crossing_changes import Interrupted

    original = api.Trial.generate("mixed", 421700)
    trial = Interrupted(original, kind, api.DT)
    before = trial.start - api.DT
    assert trial.traffic(before) == original.traffic(before)
    after = trial.start + 0.5
    person = trial.traffic(after)[trial.index]
    if kind == "normal":
        assert trial.traffic(after) == original.traffic(after)
    elif kind == "pause":
        assert person.vy == 0 and person.y == trial.original.y
    else:
        assert person.vy < 0 and person.y < trial.original.y
    weights = np.array(
        json.loads((root / "models/recovery_choice/model.json").read_text())["weights"]
    )
    traffic_module = importlib.import_module(api.__package__ + ".recovery_traffic")
    traffic = traffic_module.Traffic(trial, "following")
    result = api.drive(traffic, "interactive", weights, api.BasicRoad(traffic), observe_until=30)
    assert result["reason"] in ("complete", "late")
    assert result["min_gap"] > 0
    entry = next(
        i * api.DT for i, state in enumerate(traffic.inputs) if state[0] >= person.x - 2.65
    )
    assert entry > trial.start
    assert not -5.15 < trial.traffic(entry)[trial.index].y < 1.65


@pytest.mark.parametrize("step", [0.0, -0.05, 0.5, np.nan])
def test_invalid_crossing_control_period(modules, step):
    p, _ = modules
    with pytest.raises(ValueError):
        p.CrossingGuard(step)


@pytest.mark.parametrize("side", [-1, 1])
def test_crossing_guard_holds_from_observation_and_restarts_on_reentry(modules, side):
    p, _ = modules
    guard = p.CrossingGuard(0.05)
    person = p.Track("person", 9, -1.0, 0, side, True)
    clear = replace(person, y=2.0 if side > 0 else -5.5)
    s = replace(example(p), tracks=(person,), v=5)
    assert guard.limit(s, 2.4) < 0
    assert guard.limit(replace(s, stamp=0.05, tracks=(clear,)), 2.4) < 0
    assert guard.limit(replace(s, stamp=0.1, tracks=(clear,)), -5.0) == -5.0
    guard.limit(replace(s, stamp=0.4), 2.4)
    guard.limit(replace(s, stamp=0.6, tracks=(clear,)), 2.4)
    near = replace(s, stamp=1.3, x=4, tracks=(clear,))
    assert guard.limit(near, 2.4) < 0
    assert guard.limit(replace(near, stamp=1.85), 2.4) == 2.4


@pytest.mark.parametrize("change", ["missing", "other", "jump", "vehicle"])
def test_missing_person_does_not_start_clearance_timer(modules, change):
    p, _ = modules
    guard = p.CrossingGuard(0.05)
    person = p.Track("person", 9, -1.0, 0, 1.0, True)
    s = replace(example(p), tracks=(person,), v=5)
    guard.limit(s, 2.4)
    clear = replace(person, y=2.0)
    tracks = {
        "missing": (),
        "other": (replace(clear, key="another"),),
        "jump": (replace(clear, x=16),),
        "vehicle": (replace(clear, pedestrian=False),),
    }[change]
    for stamp in (0.05, 2.0):
        assert guard.limit(replace(s, stamp=stamp, tracks=tracks), 2.4) < 0


def test_paused_person_limits_both_lanes(modules):
    p, _ = modules
    person = p.Track("person", 18, 1.2, 0, 0, True)
    s = replace(example(p), v=6, tracks=(person,))
    home, passing = [skill.solve(s) for skill in p.APPROACH_SKILLS[:2]]
    assert home.acceleration == passing.acceleration < 0
    assert home.speed == passing.speed
    assert p.crossing_cap(replace(s, v=0), person) == 0


def test_between_tick_restart_requires_clear_road(modules):
    p, _ = modules
    person = p.Track("person", 16, 1.2, 0, 0.0, True)
    s = replace(example(p), v=5, tracks=(person,))
    plan = p.APPROACH_SKILLS[0].solve(s)
    clear = replace(person, y=2.1, vy=1)
    fresh = replace(s, stamp=0.15, tracks=(clear,))
    assert p.release_acceleration(fresh, s, plan) == 2.4
    brake = p.YieldPlanner().solve(s)
    assert p.release_acceleration(fresh, s, brake) == -5
    for traffic in [
        (),
        (person,),
        (replace(clear, key="b"),),
        (clear, replace(person, key="b")),
        (clear, p.Track("lead", 12, 0, 3)),
    ]:
        assert p.release_acceleration(replace(fresh, tracks=traffic), s, plan) == plan.acceleration


@pytest.mark.parametrize("lane", [0, 1])
def test_intermediate_speed_feedback_never_accelerates_at_paused_person(modules, lane):
    p, _ = modules
    person = p.Track("person", 14, 1.2, 0, 0, True)
    initial = replace(example(p), v=5.0, tracks=(person,))
    plan = p.APPROACH_SKILLS[lane].solve(initial)
    assert plan.acceleration < 0
    reached = replace(initial, stamp=0.3, x=1.2, v=1.5)
    assert p.release_acceleration(reached, initial, plan) == 0
    for state in (
        replace(reached, v=4.9),
        replace(reached, x=6.1),
        replace(reached, tracks=()),
        replace(reached, tracks=(person, p.Track("lead", 5, 0, 1))),
        replace(reached, tracks=(replace(person, vy=-1.2),)),
    ):
        assert p.release_acceleration(state, initial, plan) == plan.acceleration


def test_crossing_contrast_clusters_repeated_seeds(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "tools"))
    from analyze_crossing_changes import contrast

    rows = [
        dict(course="a", kind=kind, profile="following", seed=s, old_success=0, new_success=1)
        for kind in ("pause", "reverse")
        for s in (1, 2)
    ]
    result = contrast(rows, "old", "new")
    assert result["wins"] == 4 and result["seeds"] == 2
    assert result["p"] == 0.5
    with pytest.raises(ValueError, match="Unbalanced"):
        contrast(rows[:-1], "old", "new")
    with pytest.raises(ValueError, match="Duplicate"):
        contrast([*rows, rows[0]], "old", "new")


def test_lateral_audit_checks_actual_refinements(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "tools"))
    from analyze_arrival_window import lateral_sample

    record = dict(
        result=dict(
            success=0,
            reason="timeout",
            time=20,
            min_gap=1,
            sensor=0,
            entries=1,
            returns=0,
            controls=1,
            requests=1,
        ),
        trace=[dict(t=0, y=0), dict(t=0.4, y=-3.65)],
        refinements=[dict(controls=[1], end="suffix_late")],
    )
    sample = lateral_sample(record)
    assert sample["observed_return"] is None
    assert sample["late"] == 1 and sample["overrun"] == pytest.approx(0.15)
    record["trace"].append(dict(t=0.8, y=0.4))
    assert lateral_sample(record)["observed_return"] == 0.8
    record["refinements"][0]["controls"].clear()
    with pytest.raises(ValueError, match="counters"):
        lateral_sample(record)


def test_replication_rejects_missing_seed_and_changed_initial_state(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "tools"))
    import analyze_arrival_window as audit

    def protocol(*args):
        return dict(first=1, count=1, sources={"planning/recovery_choice.py": "abc"})

    monkeypatch.setattr(audit, "check_protocol", protocol)
    rows = {key: {"initial": 1} for key in audit.expected_keys(protocol())}
    assert len(rows) == 4
    monkeypatch.setattr(audit, "annotated_trials", lambda path: dict(list(rows.items())[:-1]))
    with pytest.raises(ValueError, match="Incomplete replication"):
        audit.paired_replication(tmp_path, "test")
    monkeypatch.setattr(
        audit, "annotated_trials", lambda path: {k: {"initial": path.parent.name} for k in rows}
    )
    with pytest.raises(ValueError, match="Different initial"):
        audit.paired_replication(tmp_path, "test")


@pytest.mark.parametrize("active", ["pass", "yield"])
def test_no_early_return_alongside_lead_at_crossing(modules, active):
    p, _ = modules
    selector = p.RecoverySelector(
        "interactive", np.zeros(p.basis(np.zeros((1, len(p.FEATURES)))).shape[1])
    )
    selector.active = active
    walker = p.Track("person", 37.2, -6.4, 0.0, 0.0, True)
    lead = p.Track("lead", 3.9, 0, 1.0)
    scene = p.Scene(6, 0, -3.33, 13.49, 0, 16, (lead, walker))
    selector.submit(scene)
    decision = selector.commit(scene)
    assert not decision.allowed[0] and decision.allowed[1]
    assert decision.plan.name in ("pass", "yield")
    occupied = replace(scene, stamp=6.4, tracks=(lead, replace(walker, x=17, y=-1)))
    selector.submit(occupied)
    assert selector.commit(occupied).plan.name == "yield"
    clear = replace(scene, stamp=8, tracks=(replace(lead, x=-15),))
    selector.submit(clear)
    assert selector.commit(clear).plan.name == "home"


def test_timing_diagnosis_separates_deadline_and_cruise(modules, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "tools"))
    from analyze_arrival_window import timing_band

    record = dict(success=0, reason="late", clear=18.75, cruise_estimate=23.0)
    assert timing_band(record) == "closed_at_deadline"
    record["clear"] = 16.0
    assert timing_band(record) == "late_at_cruise"
    record["cruise_estimate"] = 20
    assert timing_band(record) == "late_in_execution"
    assert timing_band(dict(record, reason="contact")) == "contact"
    assert timing_band(dict(record, success=1, reason="complete")) == "on_time"


def pass_scene(p, station=100.0):
    return p.Scene(
        0.0,
        0.0,
        0.0,
        12.0,
        0.0,
        14.0,
        (p.Track("lead", 30.0, 0.0, 4.0), p.Track("w", station, -6.4, 0.0, 0.0, True)),
    )


def predict_overtake(p, scene, *, mission=(175.0, 20.0), exits=()):
    return p.evaluate_pass(
        scene,
        p.OUTLOOK_SKILLS[1].solve(scene),
        p.intent(scene, None),
        mission,
        exits,
        reaction=p.REACTION_TIME,
        buffer=p.STOP_BUFFER,
        edge=p.CROSSING_EDGE,
    )


def test_pass_distinguishes_time_space_and_stopping_reserve(modules):
    p, _ = modules
    scene = pass_scene(p)
    f = predict_overtake(p, scene)
    assert f.reason == "feasible" and f.crossing == "w"
    assert f.return_s == pytest.approx(f.return_start_s + 3.0)
    assert f.return_x > 30 + 4 * f.return_s + 5.6
    assert f.stop_margin_m == pytest.approx(
        100 - f.return_x - 7 - f.return_speed * 0.5 - f.return_speed**2 / 8
    )
    assert f.stop_margin_m > 0 and f.deadline_margin_s > 0
    assert predict_overtake(p, scene, mission=(175, f.return_s)).reason == "feasible"
    late = predict_overtake(p, scene, mission=(175, 4))
    assert late.reason == "late_return" and late.deadline_margin_s < 0
    assert predict_overtake(p, scene, mission=(60, 20)).reason == "route_end"
    assert predict_overtake(p, replace(scene, tracks=scene.tracks[1:])) is None


def test_pass_crossing_observation_and_adjacent_stop(modules):
    p, _ = modules
    scene = pass_scene(p, 50)
    f = predict_overtake(p, scene)
    assert f.reason == "cannot_clear_lead" and f.stop_in_pass_lane
    assert predict_overtake(p, scene, exits={"w"}).crossing is None
    assert not predict_overtake(p, pass_scene(p, 20)).stop_in_pass_lane
    near = replace(scene.tracks[1], key="entering", x=44, y=6, vy=-1)
    assert predict_overtake(p, replace(scene, tracks=(*scene.tracks, near))).crossing == "entering"
    outgoing = replace(near, vy=1)
    assert predict_overtake(p, replace(scene, tracks=(*scene.tracks, outgoing))).crossing == "w"


def test_pass_checks_late_traffic_and_does_not_assume_stop_is_free(modules):
    p, _ = modules
    scene = pass_scene(p, 140)
    # A faster vehicle reaches the passing lane alongside ego after 4 s.
    rear = p.Track("rear", -35, -3.5, 21)
    assert predict_overtake(p, scene).reason == "feasible"
    blocked = replace(scene, tracks=(*scene.tracks, rear))
    assert predict_overtake(p, blocked).reason == "traffic_conflict"
    near = pass_scene(p, 50)
    assert not predict_overtake(p, replace(near, tracks=(*near.tracks, rear))).stop_in_pass_lane


@pytest.mark.parametrize("mode", ["observe", "defer", "staged", "unknown"])
def test_pass_check_needs_a_forecast_mission(modules, mode):
    p, _ = modules
    with pytest.raises(ValueError, match="Pass check"):
        p.RecoverySelector("tree", pass_check=mode)


def test_pass_forecast_is_observational_until_enabled(modules, monkeypatch):
    _, api = modules
    root = Path(__file__).parents[1]
    monkeypatch.syspath_prepend(str(root / "tools"))
    study = importlib.import_module("study_pass_feasibility")
    weights = np.array(json.loads(study.MODEL.read_text())["weights"])
    case = list(study.schedule("basic"))[1]
    raw = {mode: study.run(api.BasicRoad, case, mode, weights) for mode in ("off", *study.MODES)}
    assert raw["off"]["inputs"] == raw["observe"]["inputs"]
    assert not any("pass_forecast" in q for q in raw["off"]["trace"])
    for mode in study.MODES:
        rows = raw[mode]["trace"]
        for i, q in enumerate(rows):
            if "pass_forecast" in q:
                assert abs(q["y"]) < 0.45 and (not i or rows[i - 1]["action"] != "pass")
                if q["pass_forecast"]["deferred"]:
                    assert not q["allowed"][1] and q["action"] != "pass"
                if q["reason"] == "staged_pass":
                    assert q["pass_forecast"]["stop_in_pass_lane"] and q["allowed"][1]

    def audit(mode):
        return study.measure(json.loads(json.dumps(raw[mode])))

    assert audit("observe")["deferred"] == 0
    assert audit("defer")["deferred"] > 0
    assert audit("staged")["staged"] > 0
    raw["staged"]["trace"][0]["v"] += 1
    with pytest.raises(ValueError, match="decision inputs"):
        audit("staged")


def test_return_estimator_preserves_nominal_braking_geometry(modules):
    p, _ = modules
    scene = pass_scene(p)
    plan = p.OUTLOOK_SKILLS[1].solve(scene)
    forecast = predict_overtake(p, scene)
    model = importlib.import_module(p.ReturnEstimator.__module__)
    estimator = p.ReturnEstimator((2.0,) + (0.0,) * (len(model.FEATURES) - 1), 0.75)
    timing = estimator.estimate(scene, plan, forecast)
    assert timing.eta_s == pytest.approx(forecast.return_s + 2)
    assert timing.deadline_margin_s == pytest.approx(forecast.deadline_margin_s - 2)
    assert timing.lower_s == timing.eta_s - 0.75 and timing.upper_s == timing.eta_s + 0.75
    assert forecast == predict_overtake(p, scene)
    assert estimator.estimate(scene, plan, None) is None
    assert estimator.estimate(scene, plan, replace(forecast, reason="traffic_conflict")) is None
    assert estimator.estimate(scene, plan, replace(forecast, crossing=None)) is None
    with pytest.raises(ValueError, match="active pass check"):
        p.RecoverySelector("tree", return_estimator=estimator)


def test_invalid_timing_calibration(modules, tmp_path):
    p, _ = modules
    timing = importlib.import_module(p.ReturnEstimator.__module__)
    weights = (0.0,) * len(timing.FEATURES)
    for vector, radius in [
        (weights[:-1], 1),
        (weights, -1),
        (weights, float("nan")),
        ((float("inf"), *weights[1:]), 1),
    ]:
        with pytest.raises(ValueError, match="calibration"):
            p.ReturnEstimator(vector, radius)
    f = tmp_path / "invalid.json"
    f.write_text(
        json.dumps(dict(features=list(reversed(timing.FEATURES)), weights=weights, radius=1))
    )
    with pytest.raises(ValueError, match="features"):
        p.ReturnEstimator.load(f)


def test_return_clock_replay_and_commands(modules, monkeypatch):
    p, api = modules
    root = Path(__file__).parents[1]
    monkeypatch.syspath_prepend(str(root / "tools"))
    study = importlib.import_module("study_return_timing")
    weights = np.array(json.loads(study.MODEL.read_text())["weights"])
    model = p.ReturnEstimator.load(study.TIMING)
    case = dict(seed=873001, kind="pause", profile="following", layout="standard")
    original = study.run(api.BasicRoad, case, "observe", weights)
    timed = study.run(api.BasicRoad, case, "observe", weights, return_estimator=model)
    assert timed["inputs"] == original["inputs"]
    assert timed["trace"] != original["trace"]
    assert all("return_timing" not in q for q in original["trace"])
    row = study.score(timed, model, 0, live=True)
    assert row["status"] == "measured" and row["actual"] > 0
    first = next(q for q in timed["trace"] if "return_timing" in q)
    first["return_timing"]["eta_s"] += 0.5
    with pytest.raises(ValueError, match="Online"):
        study.score(timed, model, 0, live=True)
    for q in timed["trace"]:
        q.pop("return_timing", None)
    assert timed["trace"] == original["trace"]
