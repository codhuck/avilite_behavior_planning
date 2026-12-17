"""Native executor integration and cancellation of in-flight plan repairs."""

import importlib
import importlib.util
import sys
from concurrent.futures import Future
from pathlib import Path
from types import SimpleNamespace

import pytest
from avlite.c10_perception.c11_perception_model import EgoState


@pytest.fixture(scope="module")
def native():
    registries = {}
    for module in tuple(sys.modules.values()):
        if module is None or not getattr(module, "__name__", "").startswith("avlite."):
            continue
        for value in tuple(vars(module).values()):
            if isinstance(value, type) and isinstance(getattr(value, "registry", None), dict):
                registries[id(value.registry)] = (value.registry, dict(value.registry))
    root = Path(__file__).resolve().parents[1]
    name = "native_plan_repair_test"
    spec = importlib.util.spec_from_file_location(
        name, root / "__init__.py", submodule_search_locations=[str(root)]
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    yield SimpleNamespace(
        **{
            key: importlib.import_module(name + "." + path)
            for key, path in {
                "scene": "scenarios.plan_repair",
                "task": "execution.plan_repair_task",
                "controller": "execution.moving_task",
                "contract": "planning.plan_repair",
                "motion": "planning.repair_motion",
                "moving": "planning.moving_handover",
            }.items()
        }
    )
    for registry, saved in registries.values():
        registry.clear()
        registry.update(saved)
    for key in tuple(sys.modules):
        if key == name or key.startswith(name + "."):
            del sys.modules[key]


def test_native_physics_reaches_common_goal_after_moving_handover(native):
    result = native.scene.run_trial("exit_blocked", seed=101, policy="dependency", horizon=80)
    assert result["passed"]
    assert result["computing_distance"] > 0
    accepted = [
        e for e in result["events"] if e["event"] == "handover" and e["status"] == "accepted"
    ]
    assert accepted and accepted[0]["speed"] > 6
    assert result["final_tokens"][3] != 0
    assert not any(e["event"] == "worker_error" for e in result["events"])


def test_disabled_task_never_installs_even_a_completed_future(native):
    controller = native.controller.MovingReferenceController()
    behavior = native.contract.BehaviorPlan(0)
    state = native.moving.MotionState(0, 0, 0, 0, 8)
    controller.active = native.motion.build_motion(behavior, state)
    task = native.task.PlanRepairTask(controller, behavior, native.motion.road_geometry())
    task.observe(native.moving.MotionObservation(0, "plan-repair", "map", ()))
    future = Future()
    future.set_exception(AssertionError("disabled task must not inspect result"))
    task.future = future
    ex = SimpleNamespace(world=SimpleNamespace(ego_state=EgoState(velocity=8)), elapsed_sim_time=0)
    old = controller.active
    task.before_step(ex, tasks_enabled=False)
    assert task.disabled and task.cancelled.is_set() and controller.braking
    assert controller.active is old
    task.close()


def test_stopped_recovery_checks_a_measured_one_lane_offset(native):
    behavior = native.contract.BehaviorPlan(0)
    state = native.moving.MotionState(10, 48.9, 0.0, 0.0, 0.0)
    motion = native.motion.build_motion(behavior, state)
    obs = native.moving.MotionObservation(10, "plan-repair", "map", ())
    check = native.moving.check_handover(
        motion,
        state,
        obs,
        native.motion.road_geometry(),
        request_id=motion.request_id,
        generation=motion.generation,
        world=motion.world,
    )
    assert check.accepted, check.reason


def test_braking_follows_curve_instead_of_holding_a_straight_heading(native):
    behavior = native.contract.BehaviorPlan(0)
    controller = native.task.RepairReferenceController()
    controller.active = native.motion.build_motion(
        behavior, native.moving.MotionState(0, 0, 0, 0, 8)
    )
    row = next(row for row in controller.active.samples if -12 < row[2] < -8)
    ego = EgoState(x=float(row[1]), y=float(row[2]), theta=float(row[3]), velocity=float(row[4]))
    controller.braking = True
    controller.brake_heading = ego.theta
    command = controller.control(
        ego, control_dt=0.05, perception_model=SimpleNamespace(simulation_time=float(row[0]))
    )
    assert command.steer < 0
    assert command.acceleration == -3
