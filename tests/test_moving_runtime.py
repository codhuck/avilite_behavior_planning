"""Native executor/process lifecycle and moving handover regression tests."""

import importlib
import importlib.util
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from shapely.geometry import box


@pytest.fixture(scope="module")
def api():
    registries = {}
    for module in tuple(sys.modules.values()):
        if module is None or not getattr(module, "__name__", "").startswith("avlite."):
            continue
        for value in tuple(vars(module).values()):
            if isinstance(value, type) and isinstance(getattr(value, "registry", None), dict):
                registries[id(value.registry)] = (value.registry, dict(value.registry))
    root = Path(__file__).resolve().parents[1]
    name = "moving_runtime_test_plugin"
    spec = importlib.util.spec_from_file_location(
        name, root / "__init__.py", submodule_search_locations=[str(root)]
    )
    plugin = importlib.util.module_from_spec(spec)
    sys.modules[name] = plugin
    spec.loader.exec_module(plugin)
    try:
        yield SimpleNamespace(
            **{
                key: importlib.import_module(name + "." + module)
                for key, module in {
                    "contract": "planning.moving_handover",
                    "task": "execution.moving_task",
                    "worker": "execution.moving_worker",
                    "scenario": "scenarios.moving_maneuver",
                }.items()
            }
        )
    finally:
        for registry, previous in registries.values():
            registry.clear()
            registry.update(previous)
        for key in tuple(sys.modules):
            if key == name or key.startswith(name + "."):
                sys.modules.pop(key)


def snapshot():
    return dict(
        generation=1,
        world="w",
        frame="map",
        task="lane_transition",
        state=dict(stamp=0, x=0, y=0, yaw=0, speed=8),
        tracks=[],
        drivable=box(-10, -2, 140, 8).wkt,
        effort="coarse",
        target_y=3.5,
        lead_seconds=2,
        commit_x=70,
        finish_x=100,
    )


def test_process_result_is_detached_and_bound_to_request(api):
    worker = api.worker.MovingPlanWorker()
    request = snapshot()
    try:
        identity = worker.start(request)
        request["target_y"] = -99
        with pytest.raises(RuntimeError):
            worker.start(request)
        limit = time.perf_counter() + 8
        result = None
        while result is None and time.perf_counter() < limit:
            time.sleep(0.02)
            result = worker.poll()
        assert result is not None and result["status"] == "ready"
        assert result["plan"].request_id == identity
        assert result["plan"].samples[-1, 2] == pytest.approx(3.5)
        assert result["search"]["candidates"] > 0
        assert result["search"]["solver_seconds"] <= result["wall_seconds"]
        assert not worker.busy and worker.directory is None
    finally:
        worker.close()


def test_process_cancel_reaps_child_and_removes_response(api):
    worker = api.worker.MovingPlanWorker()
    worker.start(snapshot())
    process = worker.process
    directory = Path(worker.directory.name)
    worker.close()
    assert process.poll() is not None
    assert not directory.exists()
    assert worker.poll() is None
    worker.close()


def test_worker_rejects_forged_response(api):
    worker = api.worker.MovingPlanWorker()
    try:
        worker.start(snapshot())
        worker.process.wait(timeout=8)
        path = Path(worker.directory.name) / "result.json"
        data = json.loads(path.read_text())
        data["plan"]["generation"] += 1
        path.write_text(json.dumps(data))
        result = worker.poll()
        assert result["status"] == "error" and result["plan"] is None
        assert not worker.busy
    finally:
        worker.close()


def test_disabled_task_and_clock_reset_cancel_without_resetting_steering(api):
    from avlite.c10_perception.c11_perception_model import EgoState

    controller = api.task.MovingReferenceController(8)
    task = api.task.MovingManeuverTask(controller, box(-10, -3, 140, 8))
    state = api.contract.MotionState(0, 0, 0, 0, 8)
    task.observe(api.contract.MotionObservation(0, task.world, task.frame, ()))
    try:
        task.submit(state, target_y=3.5, commit_x=70, finish_x=100)
        controller.steering = 0.12
        ex = SimpleNamespace(
            elapsed_sim_time=0.05,
            world=SimpleNamespace(ego_state=EgoState(x=0.4, y=0, theta=0, velocity=8)),
        )
        task.before_step(ex, tasks_enabled=False)
        assert task.state == "BRAKING" and not task.worker.busy
        assert controller.steering == 0.12
        command = task.filter_command(ex, None, 0.05)
        assert command.acceleration < 0
        assert task.generation == 2
        task.reset()
        assert task.controller.active is None and task.observation is None
    finally:
        task.worker.close()


def test_unknown_observation_never_launches_work(api):
    controller = api.task.MovingReferenceController(8)
    task = api.task.MovingManeuverTask(controller, box(-10, -3, 140, 8))
    with pytest.raises(RuntimeError):
        task.submit(
            api.contract.MotionState(0, 0, 0, 0, 8), target_y=3.5, commit_x=70, finish_x=100
        )
    assert not task.worker.busy
    with pytest.raises(ValueError):
        task.observe(api.contract.MotionObservation(0, "wrong", "map", ()))


def test_native_executor_moves_during_search_and_accepts_without_stop(api):
    report = api.scenario.run_trial("lane_closure", seed=41, speed=8, effort="coarse")
    assert report["backend"] == "PlanningBasicSim/PlanningSyncExecuter"
    assert report["success"] and report["contacts"] == report["boundary_violations"] == 0
    assert report["compute_distance"] > 0
    handover = next(e for e in report["events"] if e["event"] == "handover")
    assert handover["accepted"] and handover["speed"] > 5
    assert report["max_steering_rate"] <= 0.600001
    assert report["max_tracking_error"] < 0.6
    assert report["pending_wall_seconds"] >= report["pending_sim_seconds"] * 0.99


def test_reset_allows_a_new_generation_without_latched_braking(api):
    controller = api.task.MovingReferenceController(8)
    task = api.task.MovingManeuverTask(controller, box(-10, -3, 140, 8))
    task.reset()
    assert controller.braking
    task.observe(api.contract.MotionObservation(0, task.world, task.frame, ()))
    try:
        task.submit(
            api.contract.MotionState(0, 0, 0, 0, 6), target_y=3.5, commit_x=70, finish_x=100
        )
        assert not controller.braking and controller.cruise_speed == 6
        assert task.generation == 2
    finally:
        task.worker.close()


@pytest.mark.parametrize("speed", [14, 22, 28, 33])
def test_stress_initial_population_has_no_overlapping_bodies(api, speed):
    module = importlib.import_module(api.scenario.__package__ + ".moving_stress")
    course = module.StressCourse(speed)
    for case in module.CASES:
        for seed in (201, 202):
            tracks = course.observations(case, 0, speed, seed)
            for i, actor in enumerate(tracks):
                assert not actor.polygon.intersects(box(-2.25, -0.9, 2.25, 0.9))
                for other in tracks[i + 1 :]:
                    assert not actor.polygon.intersects(other.polygon), (
                        case,
                        actor.identity,
                        other.identity,
                    )
    assert course.limits.maximum_speed > speed
    assert api.contract.HandoverLimits().maximum_speed == 15


def test_stress_hazards_start_after_initial_snapshot(api):
    module = importlib.import_module(api.scenario.__package__ + ".moving_stress")
    course = module.StressCourse(28)
    before = {p["id"]: p for p in course.poses("cut_in", 1.9, 201)}
    during = {p["id"]: p for p in course.poses("cut_in", 3, 201)}
    assert before["outer_0"]["vy"] == 0
    assert during["outer_0"]["vy"] < -1
    old = {p["id"]: p for p in course.poses("lead_brakes", 2, 201)}["lead"]
    new = {p["id"]: p for p in course.poses("lead_brakes", 3, 201)}["lead"]
    assert old["vx"] - new["vx"] == pytest.approx(7)
    assert new["x"] - old["x"] == pytest.approx(old["vx"] - 3.5)


def test_invalid_stress_speed_is_not_silently_clamped(api):
    module = importlib.import_module(api.scenario.__package__ + ".moving_stress")
    for value in (float("nan"), 0, 100):
        with pytest.raises(ValueError):
            module.StressCourse(value)
