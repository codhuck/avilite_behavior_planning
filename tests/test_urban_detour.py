"""Town10 physical approach, alternate exit, and checked handover."""

import importlib
import importlib.util
import math
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
from shapely.geometry import LineString, Point, box

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def api():
    spec = importlib.util.spec_from_file_location(
        "urban_detour_loader", ROOT / "tools/_bootstrap.py"
    )
    loader = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loader)
    plugin = loader.load_plugin().__name__
    return NS(
        detour=importlib.import_module(plugin + ".scenarios.urban_detour"),
        urban=importlib.import_module(plugin + ".scenarios.urban_town"),
        traffic=importlib.import_module(plugin + ".scenarios.traffic_safety"),
        vehicle=importlib.import_module(plugin + ".execution.vehicle_actuation"),
        switch=importlib.import_module(plugin + ".execution.switch_task"),
    )


@pytest.fixture(scope="module")
def scene(api, tmp_path_factory):
    import avlite

    path = Path(avlite.__file__).parent / "data/Town10HD_Opt.xodr"
    folder = tmp_path_factory.mktemp("town")
    spec, layout = api.urban.prepare(str(path), folder, "stopped_bus", 417, 10, clear_branch=True)
    api.detour.attach_detour(spec, layout)
    result = api.urban.UrbanTownScenario(spec, layout)
    result.detour = layout["detour"]
    return result


def test_extra_route_keeps_goal_and_exposes_all_rules(scene):
    alt = scene.detour
    assert tuple(alt["path"][-1]) == tuple(scene.route.path[-1])
    assert alt["excluded_turn"] not in alt["lane_uids"]
    assert set(alt["lights"]) <= {s.id for s in scene.spec.signals}
    assert set(alt["stops"]) == set(scene.stops)
    assert all(c["id"] in scene.crossings for c in alt["crossings"])
    assert all(
        not scene.map.lane_network[a][b].get("lane_change", False)
        for a, b in zip(alt["lane_uids"], alt["lane_uids"][1:])
    )


def agent(scene, station, length=10.27, width=3.95):
    x, y = scene.line.interpolate(station).coords[0]
    return NS(
        x=x, y=y, theta=2.61 if station == 45 else 1.7, length=length, width=width, velocity=0
    )


@pytest.mark.parametrize("length,width", [(10.27, 3.95), (3.71, 1.79)])
def test_shared_mouth_obstruction_has_priority_over_detour(api, scene, length, width):
    path = LineString(scene.detour["path"])
    ego = NS(width=1.8)
    assert api.detour.occupied(path, 24, 60, ego, [agent(scene, 45, length, width)])
    assert not api.detour.occupied(path, 24, 60, ego, [agent(scene, 55, length, width)])


@pytest.fixture
def trial(api, scene):
    from copy import copy

    scene = copy(scene)
    a = agent(scene, 55)
    scene.blockage_status = dict(state="reroute_required", obstacle_xy=(a.x, a.y))
    ego = agent(scene, 30, 3.7, 1.8)
    pm = NS(
        map=scene.map,
        simulation_time=10,
        ego_vehicle=ego,
        agent_vehicles=[a],
        environment_observation=NS(time=10, status="ok"),
    )
    ex = NS(pm=pm, local_planner=object(), world=NS(get_ego_state=lambda: ego))

    def install(ex, strategy, route):
        assert strategy == "road-rules"
        ex.local_planner = route

    coordinator = NS(request=install, last_result=dict(status="selected"))
    task = api.detour.DetourTask(scene, coordinator)
    return task, ex


def step(task, ex, stamp):
    ex.pm.simulation_time = stamp
    ex.pm.environment_observation.time = stamp
    task.before_replan(ex)


def test_handover_updates_audit_only_once(trial):
    task, ex = trial
    step(task, ex, 10)
    step(task, ex, 10.4)
    assert not task.installed
    step(task, ex, 10.5)
    assert task.installed and ex.local_planner is task.route
    audit = NS()
    task.update_audit(audit)
    old = audit.stops
    task.update_audit(audit)
    assert audit.stops is old and audit.route is task.line
    assert audit.lights == task.scene.detour["lights"]


@pytest.mark.parametrize(
    "problem", ["stale", "missing", "moving", "other_map", "occupied", "waiting", "disappeared"]
)
def test_confirmation_resets_on_new_conflict_or_invalid_evidence(trial, problem):
    task, ex = trial
    step(task, ex, 10)
    pm = ex.pm
    pm.simulation_time = 10.6
    pm.environment_observation.time = 10.6
    if problem == "stale":
        pm.environment_observation.time = 10
    elif problem == "missing":
        pm.environment_observation.status = "dropout"
    elif problem == "moving":
        pm.ego_vehicle.velocity = 0.2
    elif problem == "other_map":
        pm.map = object()
    elif problem == "occupied":
        pm.agent_vehicles.append(agent(task.scene, 45))
    elif problem == "waiting":
        task.scene.blockage_status["state"] = "waiting"
    elif problem == "disappeared":
        pm.agent_vehicles.clear()
    task.before_replan(ex)
    assert task.clear_since is None and not task.installed


def test_coordinator_must_commit_before_audit_changes(trial):
    task, ex = trial
    task.coordinator.request = lambda *args: None
    step(task, ex, 10)
    step(task, ex, 11)
    assert not task.installed
    assert task.events[-1]["action"] == "handover_rejected"


def test_walker_keeps_destination_when_unobstructed(api):
    ped = dict(x=12, y=0, length=0.6, width=0.6, heading=3.14)
    area = box(-9, -1.3, 9, 1.3)
    vehicle = dict(x=0, y=-3, length=4, width=2, heading=0, speed=0)
    assert api.traffic.crossing_exit(ped, Point(-9, -4), area, []) is None
    via, end = api.traffic.crossing_exit(ped, Point(-9, -4), area, [vehicle])
    assert area.covers(via) and end.distance(area) > 2
    assert not LineString([Point(12, 0), via, end]).intersects(api.traffic.footprint(vehicle))
    assert api.traffic.walking_path_blocked(dict(ped, x=3, y=-3), 3.14, 1.5, [vehicle])


def test_urgent_brake_and_hold_clear_throttle(api):
    tracker = api.vehicle.TownAudiTracker()
    assert tracker.update(1.4, 3.1, 0.1).throttle > 0
    for speed in (3, 1.6, 0.3, 0):
        pedals = tracker.update(-4, speed, 0.1)
        assert pedals.throttle == 0 and 0 < pedals.brake <= 1
    with pytest.raises(ValueError):
        tracker.update(1, float("nan"), 0.1)


def test_audi_compensates_only_on_downshift_during_queue_stop(api):
    tracker = api.vehicle.TownAudiTracker()
    before = tracker.update(-4, 2.703, 0.1)
    assert tracker.gear == 3
    assert before.brake == pytest.approx((4 - 0.34 * 2.703) / 9)

    shift = tracker.update(-4, 2.477, 0.1)
    assert tracker.gear == 2
    assert shift.throttle == 0 and 0 < shift.brake < before.brake
    assert shift.requested_acceleration == -4
    assert shift.measured_acceleration == pytest.approx(-2.26)
    assert shift.brake == pytest.approx((4 - 1.25 * 2.477) / 4)

    after = tracker.update(-4, 2.077, 0.1)
    assert tracker.gear == 2
    assert after.brake == pytest.approx((4 - 0.34 * 2.077) / 9)
    tracker.update(1, 3, 0.1)
    assert tracker.update(-4, 2.477, 0.1).brake == shift.brake


@pytest.mark.parametrize(
    "requested,speed,dt",
    [(-1.2, 2.45, 0.1), (-4, 2.5, 0.1), (-4, 1.2, 0.1), (-4, 2.45, 0.05)],
)
def test_audi_preserves_gentle_braking_and_other_shift_regimes(api, requested, speed, dt):
    tracker = api.vehicle.TownAudiTracker()
    pedals = tracker.update(requested, speed, dt)
    assert pedals.throttle == 0
    assert pedals.brake == pytest.approx((-requested - 0.34 * speed) / 9)


def test_wait_upstream_of_turn_until_fresh_clearance(api, scene):
    carla = importlib.import_module(api.urban.__package__ + ".urban_carla")
    target = scene.target_crossing
    area = scene.crossings[target]
    other = NS(length=3.7, velocity=0, x=area.centroid.x, y=area.centroid.y - 3)
    ego = agent(scene, min(scene.stops.values()) - 4, length=3.7, width=1.8)

    def sample(occupied, time=10):
        marker = carla.CrossingOccupancy(id="observed", map_ref=target, occupied=occupied)
        return NS(time=time, markers=[marker], status="ok")

    pm = NS(
        ego_vehicle=ego,
        agent_vehicles=[other],
        simulation_time=10,
        environment_observation=sample(True),
    )
    assert carla.junction_hold(scene, pm) == target
    pm.environment_observation = sample(None)
    assert carla.junction_hold(scene, pm, target) == target
    pm.environment_observation = sample(False, 9)
    assert carla.junction_hold(scene, pm, target) == target
    pm.environment_observation = sample(False)
    assert carla.junction_hold(scene, pm, target) is None
    pm.environment_observation = sample(True)
    ego.velocity = 5
    assert carla.junction_hold(scene, pm) is None
    ego.velocity = 0
    pm.agent_vehicles = []
    assert carla.junction_hold(scene, pm) is None


def test_clear_crossing_envelope_is_local_and_monotone(api):
    import numpy as np

    rules = importlib.import_module(
        api.urban.__package__.rsplit(".", 1)[0] + ".planning.hdmap_behavior"
    )
    cap = rules.HDMapRuleVelocityPlanner.clear_crossing_cap
    limits = cap(2.0, 12.0, np.array([-1.0, 0.0, 6.0, 9.0, 10.0, 15.0]))
    assert limits[0] == limits[1] == pytest.approx(20**0.5)
    assert np.all(np.diff(limits) <= 0)
    assert limits[3] > 2.0
    assert list(limits[-2:]) == [2.0, 2.0]


def test_farther_clear_crossing_does_not_erase_nearer_cap(api, monkeypatch):
    rules = importlib.import_module(
        api.urban.__package__.rsplit(".", 1)[0] + ".planning.hdmap_behavior"
    )
    monkeypatch.setattr(rules.PluginSettings, "profile_clear_crossings", True)
    planner = rules.HDMapBehaviorPlanner.__new__(rules.HDMapBehaviorPlanner)
    planner.env = NS(ego_vehicle=NS(length=3.7))
    obs = NS(crossings={"near": False, "far": False})
    plan = NS()
    for key, distance in (("near", 1), ("far", 25)):
        rule = NS(feature=NS(id=key, kind=NS(value="crosswalk")), exit_s=None)
        assert planner._crossing_rule(rule, distance, 0, 0, obs, True, plan) is None
    assert plan.clear_crossing_distance == 1 and plan.rule_id == "near"
    obs.crossings["far"] = True
    assert planner._crossing_rule(rule, 25, 0, 0, obs, True, plan)[0] == "YIELD_PEDESTRIAN"


def test_low_speed_upshift_releases_throttle_for_one_tick(api):
    tracker = api.vehicle.TownAudiTracker()
    tracker.update(-1, 1.1, 0.1)
    assert tracker.gear == 1
    assert tracker.update(0.9, 1.12, 0.1).throttle == 0
    assert tracker.gear == 2
    assert tracker.update(0.9, 1.6, 0.1).throttle > 0


@pytest.fixture(scope="module")
def approach(api, tmp_path_factory):
    import avlite

    path = Path(avlite.__file__).parent / "data/Town10HD_Opt.xodr"
    folder = tmp_path_factory.mktemp("upstream")
    spec, layout = api.urban.prepare(str(path), folder, "stopped_bus", 417, 10)
    goal = api.detour.GlobalPlan.from_file(spec.route).path[-1]
    actors = [vars(a).copy() for a in spec.actors]
    api.detour.attach_detour(spec, layout, upstream=True)
    assert [vars(a) for a in spec.actors] == actors
    result = api.urban.UrbanTownScenario(spec, layout)
    result.detour = layout["detour"]
    assert [lane.uid for lane in result.route.lane_path] == layout["primary_lane_uids"]
    result.early_detour = layout["early_detour"]
    result.blockage_status = {}
    assert tuple(result.route.path[-1]) == tuple(goal)
    return result


def test_handover_copies_plan_without_cloning_lane_graph(api, approach):
    for route in (approach.route, api.detour._plan(approach.early_detour, approach.map)):
        other = api.switch.copy_route(route)
        assert other is not route and other.lane_path is not route.lane_path
        assert other.path is not route.path and other.velocity is not route.velocity
        assert other.lane_path
        assert all(lane is approach.map.lane_by_uid[lane.uid] for lane in other.lane_path)
        other.lane_path.clear()
        assert route.lane_path


def test_early_branch_excludes_both_access_and_reentry(approach):
    alt = approach.early_detour
    assert alt["excluded_turn"] in approach.detour["lane_uids"]
    assert alt["excluded_turn"] not in alt["lane_uids"]
    assert set(alt["excluded_reentry"]).isdisjoint(alt["lane_uids"])
    assert set(alt["lights"]) <= {s.id for s in approach.spec.signals}
    assert all(c["id"] in approach.crossings for c in alt["crossings"])
    assert all(
        not approach.map.lane_network[a][b].get("lane_change", False)
        for a, b in zip(alt["lane_uids"], alt["lane_uids"][1:])
    )


@pytest.fixture
def early(api, approach, trial, scene):
    from copy import copy

    old, ex = trial
    road = copy(approach)
    ex.pm.ego_vehicle = agent(road, 1, 3.7, 1.8)
    ex.world.get_ego_state = lambda: ex.pm.ego_vehicle
    ex.pm.map = road.map
    ex.pm.agent_vehicles = [agent(scene, 45)]
    return api.detour.DetourTask(road, old.coordinator), ex


def test_early_handover_requires_persistent_shared_blockage_and_clear_exit(early):
    task, ex = early
    for i in range(55):
        step(task, ex, i / 10)
    assert not task.installed and task.scene.gate_distance is not None
    step(task, ex, 5.5)
    assert task.installed and ex.local_planner is task.early_route
    assert task.scene.gate_distance is None
    audit = NS()
    task.update_audit(audit)
    assert audit.route is task.early_line
    assert audit.lights == task.early["lights"]
    assert task.scene.stops == task.early["stops"] == {}


@pytest.mark.parametrize("change", ["moving", "dropout", "gap", "far", "one_branch"])
def test_shared_evidence_must_be_continuous(early, scene, change):
    task, ex = early
    for i in range(51):
        step(task, ex, i / 10)
    a = ex.pm.agent_vehicles[0]
    if change == "moving":
        a.velocity = 1
    elif change == "dropout":
        ex.pm.environment_observation.status = "dropout"
    elif change == "far":
        ex.pm.ego_vehicle.x += 100
    elif change == "one_branch":
        ex.pm.agent_vehicles = [agent(scene, 55)]
    if change != "gap":
        step(task, ex, 5.1)
        if change == "dropout":
            assert task.scene.gate_distance is not None
    ex.pm.environment_observation.status = "ok"
    ex.pm.ego_vehicle = agent(task.scene, 1, 3.7, 1.8)
    ex.pm.agent_vehicles = [agent(scene, 45)]
    step(task, ex, 5.2 if change != "gap" else 5.4)
    step(task, ex, 5.5)
    assert not task.installed and not task.mission_blocked


def test_no_early_commit_into_occupied_branch(early):
    task, ex = early
    other = agent(task.scene, 0, 4, 1.8)
    other.x, other.y = task.early_line.interpolate(task.early["fork_s"] + 10).coords[0]
    ex.pm.agent_vehicles.append(other)
    for i in range(61):
        step(task, ex, i / 10)
    assert not task.installed and not task.mission_blocked
    ex.pm.agent_vehicles.pop()
    for i in range(61, 67):
        step(task, ex, i / 10)
    assert task.installed


def test_explicit_blocked_mission_after_last_fork(trial):
    task, ex = trial
    a = agent(task.scene, 45)
    ex.pm.agent_vehicles = [a]
    task.scene.blockage_status["obstacle_xy"] = (a.x, a.y)
    for i in range(50):
        step(task, ex, i / 10)
    assert not task.mission_blocked
    step(task, ex, 5)
    assert task.mission_blocked and not task.installed
    assert task.events[-1]["action"] == "mission_blocked"


def test_closing_limit_tracks_neighbour_even_before_lane_change(api):
    ego = NS(x=0, y=0, theta=0, length=4, width=1.8)
    car = NS(x=11, y=3.5, theta=0, length=4, width=1.8, velocity=3)
    limit = api.traffic.merge_speed_limit
    assert limit(ego, [car], 0) == pytest.approx(4.6)
    assert limit(ego, [car], 0.2) == pytest.approx(4.9)
    closer = NS(**{**vars(car), "x": 8, "y": 2})
    assert limit(ego, [car, closer], 0) == pytest.approx(3.1)
    assert limit(ego, [closer, car], 0) == pytest.approx(3.1)


@pytest.mark.parametrize("side", [-1, 1])
def test_diversion_yields_before_turning_vehicle_reaches_lane(api, side):
    ego = NS(x=0, y=0, theta=0, length=4, width=1.8)
    car = NS(x=10, y=side * 9, theta=-side * math.pi / 2, length=4, width=1.8, velocity=3)
    limit = api.traffic.merge_speed_limit
    # The front of the crossing car is 6.1 m from ego's swept corridor.
    assert limit(ego, [car], 0) is None
    assert limit(ego, [car], 0.1) == pytest.approx((10 - 2 - 0.9 - 2) / 2)
    assert limit(ego, [car], 0.4) is None
    car.theta *= -1
    assert limit(ego, [car], 0.1) is None


def test_diversion_detects_turn_before_vehicles_are_parallel(api):
    # Town10 queue, seed 822, 1.2 s before the recorded side impact.
    ego = NS(x=98.9, y=-65.5, theta=-1.6, length=3.7, width=1.8)
    car = NS(x=94.4, y=-71.6, theta=-0.4, length=3.7, width=1.8, velocity=3.8)
    limit = api.traffic.merge_speed_limit
    assert 0 < limit(ego, [car], 0) < 3
    car.y = -60
    assert limit(ego, [car], 0) is None


@pytest.mark.parametrize(
    "changes",
    [dict(x=-7), dict(y=7), dict(theta=3.14), dict(theta=1.57), dict(length=0.6), dict(velocity=0)],
)
def test_closing_limit_ignores_unrelated_actors_and_old_observations(api, changes):
    ego = NS(x=0, y=0, theta=0, length=4, width=1.8)
    car = NS(x=11, y=3.5, theta=0, length=4, width=1.8, velocity=3)
    limit = api.traffic.merge_speed_limit
    assert limit(ego, [car], 0.4) is None
    assert limit(ego, [car], -0.1) is None
    assert limit(ego, [NS(**{**vars(car), **changes})], 0) is None
