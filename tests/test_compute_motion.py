"""Asynchronous scheduling, censored timing and measured-state handover contracts."""

import importlib
import importlib.util
import sys
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
from avlite.c10_perception.c11_perception_model import EgoState, PerceptionModel
from avlite.c20_planning.c21_planning_model import GlobalPlan
from avlite.c50_common.c54_trajectory_tracker import TrajectoryTracker
from shapely.geometry import box


@pytest.fixture(scope="module")
def api():
    # Keep AVLite's process-global strategy registries isolated from other
    # tests that intentionally load this checkout under a different module name.
    registries = {}
    for module in tuple(sys.modules.values()):
        if module is None or not getattr(module, "__name__", "").startswith("avlite."):
            continue
        for value in tuple(vars(module).values()):
            if isinstance(value, type) and isinstance(getattr(value, "registry", None), dict):
                registry = value.registry
                registries[id(registry)] = (registry, dict(registry))
    root = Path(__file__).resolve().parents[1]
    name = "compute_motion_test_plugin"
    spec = importlib.util.spec_from_file_location(
        name, root / "__init__.py", submodule_search_locations=[str(root)]
    )
    plugin = importlib.util.module_from_spec(spec)
    sys.modules[name] = plugin
    spec.loader.exec_module(plugin)
    try:
        yield SimpleNamespace(
            p=plugin,
            **{
                key: importlib.import_module(plugin.__name__ + "." + module)
                for key, module in {
                    "schedule": "planning.computation",
                    "worker": "execution.compute_worker",
                    "task": "execution.compute_task",
                    "parking": "parking.precomputed",
                    "scenario": "scenarios.compute_motion",
                }.items()
            },
        )
    finally:
        for registry, previous in registries.values():
            registry.clear()
            registry.update(previous)
        for key in tuple(sys.modules):
            if key == name or key.startswith(name + "."):
                sys.modules.pop(key)


def test_censored_time_is_not_a_fast_success(api, tmp_path):
    m = api.schedule
    model = m.RuntimeModel(
        [
            m.RuntimeSample("full", 1, True),
            m.RuntimeSample("full", 2, False),
            m.RuntimeSample("full", 8, True),
        ],
        fallback=5,
    )
    assert model.estimate("full", 0.5) == (8, True)
    assert model.estimate("full", 0.9, elapsed=3) == (5, True)
    unresolved = m.RuntimeModel([m.RuntimeSample("full", 10, False)], fallback=5)
    assert unresolved.estimate("full") == (10, False)
    assert unresolved.estimate("coarse") == (5, False)
    model.save(tmp_path / "runtime.json")
    assert m.RuntimeModel.load(tmp_path / "runtime.json").estimate("full") == model.estimate("full")
    with pytest.raises(ValueError):
        m.RuntimeSample("full", float("nan"), True)


def test_dynamic_guard_yields_to_future_crossing_and_resumes_after_clear_gap(api):
    import numpy as np

    dynamic = importlib.import_module(api.p.__name__ + ".execution.dynamic_clearance")
    guard = dynamic.DynamicClearanceTask()
    ego = EgoState(x=0, y=0, theta=0, velocity=1.2, length=4.5, width=1.8)
    ex = SimpleNamespace(
        elapsed_sim_time=0.0,
        pm=SimpleNamespace(ego_vehicle=ego),
        motion_holds={},
        local_planner=SimpleNamespace(poses=np.array([[x, 0, 0] for x in np.arange(0, 15, 0.1)])),
    )
    ex.hold_motion = lambda owner, reason: ex.motion_holds.update({owner: reason})
    ex.release_motion = lambda owner: ex.motion_holds.pop(owner, None)
    actor = dynamic.MovingFootprint("pedestrian", box(4.7, -4.3, 5.3, -3.7), 0, 1.5)
    guard.observe([actor], 0)
    guard.before_step(ex)
    assert guard.state == "YIELD" and guard.conflicts == ["pedestrian"]
    assert guard in ex.motion_holds
    # Current footprint does not intersect the lane: prediction is essential.
    assert not actor.polygon.intersects(box(-3, -1, 10, 1))
    for stamp in (0.1, 0.4):
        ex.elapsed_sim_time = stamp
        guard.observe([], stamp)
        guard.before_step(ex)
        assert guard in ex.motion_holds
    ex.elapsed_sim_time = 0.65
    guard.observe([], 0.65)
    guard.before_step(ex)
    assert guard.state == "CLEAR" and not ex.motion_holds
    ex.elapsed_sim_time = 1.0
    guard.before_step(ex)
    assert guard.state == "UNKNOWN" and guard in ex.motion_holds


def test_dynamic_guard_checks_stationary_ego_and_sweeps_fast_actors(api):
    dynamic = importlib.import_module(api.p.__name__ + ".execution.dynamic_clearance")
    ego = EgoState(x=0, y=0, theta=0, velocity=0, length=4.5, width=1.8)
    guard = dynamic.DynamicClearanceTask()
    crossing = dynamic.MovingFootprint("car", box(-1, -12, 1, -10), 0, 8)
    guard.observe([crossing], 0)
    assert guard.conflicts_with(ego, None) == ["car"]
    away = dynamic.MovingFootprint("away", box(-1, -12, 1, -10), 0, -8)
    guard.observe([away], 0)
    assert guard.conflicts_with(ego, None) == []
    with pytest.raises(ValueError):
        guard.observe([crossing, crossing], 0)
    with pytest.raises(ValueError):
        dynamic.MovingFootprint("bad", box(0, 0, 1, 1), float("nan"), 0)


def test_benchmark_geometry_is_paired_and_future_obstacles_are_hidden(api):
    module = importlib.import_module(api.p.__name__ + ".scenarios.compute_benchmark")
    clear = module.ParkingTrial.generate(101, "open")
    changed = module.ParkingTrial.generate(101, "changed_obstacle")
    assert clear.entries == changed.entries
    assert clear.offsets == changed.offsets
    assert clear.specification() == module.ParkingTrial.generate(101, "open").specification()
    assert clear.entries != module.ParkingTrial.generate(102, "open").entries
    assert changed.observations(0.999) == []
    obstacle = changed.observations(1.0)[0]
    assert obstacle.intersects(changed.options()[0].request.bay)
    assert not obstacle.intersects(changed.options()[1].request.bay)
    assert clear.observations(120) == []
    with pytest.raises(ValueError):
        module.ParkingTrial.generate(1, "undefined")


def test_benchmark_failure_and_fallback_are_not_counted_as_neural_success(api):
    module = importlib.import_module(api.p.__name__ + ".scenarios.compute_benchmark")
    report = dict(
        events=[
            dict(event="selection", scheduler_seconds=0.01, selector={"source": "rule_fallback"}),
            dict(event="dispatch", selector={"source": "rule_fallback"}),
            dict(event="handover_rejected", snapshot_age=4),
        ],
        state="COMPLETE",
        simulated_seconds=121,
        wall_seconds=10,
        collisions=0,
        physics_contacts=[],
        boundary_violations=0,
        stopped_while_computing=3,
        compute_distance=4,
    )
    metrics = module.episode_metrics(report, 120, "diffusion")
    assert not metrics["success"]
    assert not metrics["neural_dispatch_verified"]
    assert metrics["fallback_selections"] == 1
    assert metrics["rejected_handovers"] == 1
    assert metrics["snapshot_ages"] == [4]
    report["simulated_seconds"] = 100
    report["physics_contacts"] = [dict(other="vehicle")]
    assert not module.episode_metrics(report, 120, "diffusion")["success"]


def test_benchmark_pairing_and_small_sample_uncertainty(api):
    module = importlib.import_module(api.p.__name__ + ".scenarios.compute_benchmark")
    metrics = dict(
        success=True,
        collision=False,
        boundary_violation=False,
        fallback_selections=0,
        neural_dispatch_verified=True,
        rejected_handovers=0,
        dispatches=1,
        stopped_while_computing=0,
        simulated_seconds=20,
        selection_seconds=[0.001],
    )
    rows = [
        dict(
            method=m,
            layout_seed=i,
            case="open",
            policy_seed=41,
            metrics=dict(metrics, success=m == "diffusion"),
        )
        for i in range(2)
        for m in ("diffusion", "classifier")
    ]
    result = module.summarize(rows)
    paired = result["paired"]["diffusion"]
    assert paired["pairs"] == 2
    assert paired["success_rate_difference"] == 1
    assert paired["layout_bootstrap_95"] is None
    assert paired["conditional_mean_time_difference"] is None
    assert module.wilson(2, 2)[0] < 0.5
    with pytest.raises(ValueError, match="Repeated"):
        module.summarize(rows + rows[:1])
    rows[0]["simulator"] = "CARLA"
    rows[1]["simulator"] = "BasicSim"
    with pytest.raises(ValueError, match="pool"):
        module.summarize(rows)


def test_carla_cleanup_flushes_removals_once(api):
    module = importlib.import_module(api.p.__name__ + ".scenarios.compute_carla")
    calls = []
    adapter = object.__new__(module.ComputeCarlaWorld)
    adapter.world = SimpleNamespace(tick=lambda: calls.append("tick"))
    adapter.actors = [
        SimpleNamespace(is_alive=True, destroy=lambda: calls.append("vehicle")),
        SimpleNamespace(
            is_alive=True, stop=lambda: calls.append("stop"), destroy=lambda: calls.append("sensor")
        ),
    ]
    adapter.close()
    adapter.close()
    assert calls == ["stop", "sensor", "vehicle", "tick"]
    assert adapter.actors == []


def test_temporal_completion_cost_and_budget_admission(api):
    import numpy as np

    module = importlib.import_module(api.p.__name__ + ".planning.temporal_diffusion")
    x = np.zeros((2, 22), np.float32)
    x[:, 3] = 20 / 60  # maneuver
    x[:, 4] = 4 / 10  # search ready
    x[:, 20] = 8 / 60  # approach arrival
    x[1, 7] = 1  # wait rather than approach
    updated = module.completion_features(x, 2)
    np.testing.assert_allclose(updated[:, 21] * 120, [28, 34], atol=1e-5)
    np.testing.assert_allclose(x[:, 4], [0.4, 0.4])  # input remains unchanged
    table = [
        dict(bucket=1, steps=2, draws=8, p95_seconds=0.001, expected_utility=0.85),
        dict(bucket=1, steps=12, draws=24, p95_seconds=0.01, expected_utility=0.95),
    ]
    assert module.select_budget(table, 1, 1, 0.02)["steps"] == 12
    assert module.select_budget(table, 1, 0.01, 0.02)["steps"] == 2
    assert module.select_budget(table, 1, 1, 0.002)["steps"] == 2
    with pytest.raises(TimeoutError):
        module.select_budget(table, 1, 1, 0.0001)


def test_temporal_models_provenance_and_expiry_stop(api, monkeypatch, tmp_path):
    import json

    import numpy as np

    module = importlib.import_module(api.p.__name__ + ".planning.temporal_diffusion")
    root = Path(__file__).resolve().parents[1]
    actor = root / "models/behavior_diffusion/d3pm.npz"
    head = root / "models/behavior_usability/usability.npz"
    budgets = root / "models/behavior_usability/budgets.json"
    runtime = api.schedule.RuntimeModel(fallback=1)
    scheduler = module.TemporalDiffusionScheduler(runtime, actor, head, budgets)
    options = api.scenario.make_options()
    scheduler.observe_options(options, [], length=4.5, width=1.8)
    clock = [0.0]
    monkeypatch.setattr(module, "time", SimpleNamespace(perf_counter=lambda: clock[0]))

    def expired(features, mask, **kwargs):
        votes = np.zeros(len(mask))
        votes[np.flatnonzero(mask)[0]] = 1
        clock[0] = 200
        return votes, {"denoising_steps": 12, "chains": []}

    monkeypatch.setattr(scheduler.model, "generate", expired)
    decision = scheduler.choose([o.option for o in options], 0, 2, 100, policy="guided_diffusion")
    assert decision is None
    assert scheduler.last_selection["source"] == "stop"
    assert scheduler.last_selection["fallback_reason"] == "selected_action_expired_during_sampling"
    altered = json.loads(budgets.read_text())
    altered["usability_sha256"] = "different-model"
    bad = tmp_path / "budgets.json"
    bad.write_text(json.dumps(altered))
    with pytest.raises(ValueError, match="does not match"):
        module.TemporalDiffusionScheduler(runtime, actor, head, bad)


def test_adaptive_diffusion_executes_actual_budget_in_native_avlite(api):
    module = importlib.import_module(api.p.__name__ + ".planning.temporal_diffusion")
    root = Path(__file__).resolve().parents[1]

    def factory(runtime):
        return module.TemporalDiffusionScheduler(
            runtime,
            root / "models/behavior_diffusion/d3pm.npz",
            root / "models/behavior_usability/usability.npz",
            root / "models/behavior_usability/budgets.json",
            seed=3,
        )

    report = api.scenario.run_episode(
        api.schedule.RuntimeModel(fallback=1),
        policy="adaptive_diffusion",
        deadline=55,
        scheduler_factory=factory,
    )
    assert report["state"] == "COMPLETE"
    assert report["collisions"] == report["boundary_violations"] == 0
    selections = [e["selector"] for e in report["events"] if e["event"] == "dispatch"]
    assert selections and all(s["source"] == "adaptive_diffusion" for s in selections)
    for selection in selections:
        budget = selection["temporal"]
        assert selection["denoising_steps"] == budget["steps"]
        assert selection["draws"] == budget["draws"]
        assert len(selection["diffusion_times"]) == budget["steps"] + 1
        assert selection["diffusion_times"][-1] == 0


def test_usability_training_uses_disjoint_complete_counterfactual_groups(api):
    import hashlib
    import json

    module = importlib.import_module(api.p.__name__ + ".planning.usability")
    root = Path(__file__).resolve().parents[1]
    source = root / "data/behavior_usability/outcomes.json"
    data = json.loads(source.read_text())
    model = module.UsabilityModel.load(root / "models/behavior_usability/usability.npz")
    assert model.metadata["source_sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()
    groups = [set(ids) for ids in data["splits"].values()]
    assert not any(a & b for i, a in enumerate(groups) for b in groups[i + 1 :])
    for ids in groups:
        for geometry in ids:
            rows = [r for r in data["records"] if r["geometry_id"] == geometry]
            assert {r["action_index"] for r in rows} == set(range(8))
            assert len(rows) == 8
            for row in rows:
                assert row["success"] == (
                    row["state"] == "COMPLETE"
                    and not row["collisions"]
                    and not row["boundary_violations"]
                )
    budgets = json.loads((root / "models/behavior_usability/budgets.json").read_text())
    assert budgets["split"] == "validation"
    assert budgets["usability_sha256"] == model.digest
    assert budgets["dataset_sha256"] == model.metadata["source_sha256"]
    assert set(budgets["geometry_ids"]) <= set(data["splits"]["validation"])
    assert budgets["supervision"] == "measured forced-action mission completion"


def test_joint_avoids_passed_stopping_window_and_respects_deadline(api):
    m = api.schedule
    scheduler = m.JointComputeScheduler(m.RuntimeModel(fallback=4))
    options = [m.HandoverOption("near", 0.5, 20), m.HandoverOption("far", 8, 20)]
    decision = scheduler.choose(options, 0, 2, 60)
    assert decision.option == "far"
    assert scheduler.choose(options, 0, 2, 60, policy="early").option == "far"
    assert scheduler.choose(options, 0, 2, 1) is None
    assert scheduler.choose(options, 20, 2, 60) is None
    assert (
        scheduler.choose(options, 0, 2, 60, excluded={("far", "coarse"), ("far", "full")}) is None
    )


def test_motion_profiles_include_braking_and_runtime_clock_ratio(api):
    m = api.schedule
    assert m.approach_time(1, 3, 2) == float("inf")
    assert m.approach_time(10, 0, 2) > 5
    model = m.RuntimeModel([m.RuntimeSample("full", 8, True)])
    scheduler = m.JointComputeScheduler(model)
    option = [m.HandoverOption("a", 6, 20, ("full",))]
    joint = scheduler.choose(option, 0, 1, 90)
    early = scheduler.choose(option, 0, 1, 90, policy="early")
    assert joint.speed < early.speed
    assert scheduler.choose(option, 0, 1, 90, sim_per_wall=2).ready_seconds == 16


def test_scheduler_exhausted_overhead_does_not_return_partial_best(api, monkeypatch):
    m = api.schedule
    values = iter([0, 0.1, 0.1])
    monkeypatch.setattr(m.time, "perf_counter", lambda: next(values))
    scheduler = m.JointComputeScheduler(m.RuntimeModel(), overhead_budget=0.01)
    assert scheduler.choose([m.HandoverOption("a", 5, 10)], 0, 0, 60) is None


def make_planner(api, option):
    pose = option.entry_pose
    ego = EgoState(x=pose[0], y=pose[1], theta=pose[2], velocity=0, length=4.5, width=1.8)
    pm = PerceptionModel(ego_vehicle=ego)
    pm.simulation_time = 1.0
    path = [pose[:2], (pose[0] + 0.1, pose[1])]
    route = GlobalPlan(
        path=path, velocity=[0, 0], trajectory=TrajectoryTracker(path=path, velocity=[0, 0])
    )
    return api.p.ParkingPlanner(route, pm)


def test_handover_rechecks_new_obstacle_position_goal_and_age(api):
    option = api.scenario.make_options()[0]
    solution = api.worker.solve_snapshot(api.scenario.worker_snapshot(option, "full"))
    planner = make_planner(api, option)
    # Every failure leaves the original request/path intact.
    with pytest.raises(ValueError, match="current obstacle"):
        planner.install_solution(option.request, solution, [box(12, 7, 14, 9)], 1.0)
    assert planner.request is None and planner.poses is None
    planner.pm.ego_vehicle.x += 0.5
    with pytest.raises(ValueError, match="initiation"):
        planner.install_solution(option.request, solution, [], 1.0)
    planner.pm.ego_vehicle.x -= 0.5
    with pytest.raises(ValueError, match="fresh"):
        planner.install_solution(option.request, solution, [], 0.6)
    with pytest.raises(ValueError, match="different goal"):
        planner.install_solution(replace(option.request, goal=(14, 8, 0)), solution, [], 1.0)
    planner.install_solution(option.request, solution, [], 1.0)
    assert planner.state == "PARKING_APPROACH"
    assert planner.export_solution() == solution
    planner.pm.ego_vehicle.velocity = 1.0
    with pytest.raises(ValueError, match="stopped"):
        planner.install_solution(option.request, solution, [], 1.0)


def test_solution_rejects_discontinuity_and_direction_forgery(api):
    with pytest.raises(ValueError):
        api.parking.ParkingSolution(((1, ((0, 0, 0), (10, 0, 0))),))
    with pytest.raises(ValueError, match="direction"):
        api.parking.ParkingSolution(((-1, ((0, 0, 0), (0.04, 0, 0))),))


def test_real_subprocess_has_bounded_ownership_and_cancel(api):
    worker = api.worker.ParkingComputeWorker(timeout=0.15)
    snapshot = api.scenario.worker_snapshot(api.scenario.make_options()[0], "full")
    snapshot["injected_delay_seconds"] = 2
    try:
        worker.start(snapshot)
        process = worker.process
        with pytest.raises(RuntimeError):
            worker.start(snapshot)
        time.sleep(0.16)
        result = worker.poll()
        assert result.status == "cancelled" and result.reason == "timeout"
        assert result.wall_seconds >= 0.15
        assert process.poll() is not None and not worker.busy
        assert worker.poll() is None
    finally:
        worker.close()


def test_native_executor_moves_while_real_worker_runs_and_finishes_parking(api):
    model, logs = api.scenario.calibrate(1)
    assert all(row["status"] == "ready" for row in logs)
    report = api.scenario.run_episode(model, injected_delay=0.5)
    assert report["state"] == "COMPLETE", report["reason"]
    assert report["compute_distance"] > 0.3
    assert report["compute_ticks"] > 5
    assert report["compute_wall_seconds"] >= report["compute_sim_seconds"] * 0.99
    assert report["collisions"] == report["boundary_violations"] == 0
    assert any(e["event"] == "handover" for e in report["events"])
    assert sum(t["busy"] for t in report["trace"]) == report["compute_ticks"]


def test_future_pose_is_revalidated_after_obstacle_changes(api):
    model = api.schedule.RuntimeModel(fallback=1)
    report = api.scenario.run_episode(model, case="changed_obstacle", injected_delay=1)
    assert report["collisions"] == report["boundary_violations"] == 0
    assert any(e["event"] == "handover_rejected" for e in report["events"])
    assert report["state"] == "COMPLETE", report["reason"]
    assert [e["option"] for e in report["events"] if e["event"] == "handover"] == ["bay_1"]


def fake_task(api):
    option = api.scenario.make_options()[0]
    planner = make_planner(api, option)
    ego = planner.pm.ego_vehicle
    ego.x = 0
    route = planner.global_plan
    holds = {}
    ex = SimpleNamespace(
        pm=planner.pm,
        world=SimpleNamespace(),
        elapsed_sim_time=1.0,
        controller=api.p.ParkingController(),
        local_planner=planner,
        global_planner=SimpleNamespace(global_plan=route),
        motion_holds=holds,
        hold_motion=lambda owner, reason: holds.__setitem__(owner, reason),
        release_motion=lambda owner: holds.pop(owner, None),
        invalidate_planning=lambda: None,
    )

    class Worker:
        busy = False
        elapsed = 0.1
        closed = False
        corrupt = False

        def start(self, snapshot):
            self.snapshot = snapshot
            self.busy = True
            return "request"

        def poll(self):
            if not self.corrupt:
                return None
            self.busy = False
            return api.worker.ComputeResult(
                "request",
                self.snapshot["generation"] + 1,
                self.snapshot["world_token"],
                self.snapshot["option"],
                self.snapshot["effort"],
                0.1,
                "infeasible",
            )

        def cancel(self, reason):
            self.busy = False
            self.closed = True
            return None

    worker = Worker()
    task = api.task.ComputeParkingTask()
    task.configure(
        ex,
        [option],
        api.schedule.JointComputeScheduler(api.schedule.RuntimeModel()),
        deadline=90,
        world_token="original",
        worker=worker,
    )
    task.observe([], 1.0, world_token="original")
    return task, ex, worker, planner


def test_task_disable_and_reset_cancel_owned_work(api):
    task, ex, worker, original = fake_task(api)
    task.execute(ex)
    assert worker.busy
    with pytest.raises(RuntimeError):
        task.reset()
    task.before_step(ex, tasks_enabled=False)
    assert worker.closed and task.state == "CANCELLED" and task in ex.motion_holds
    task.prepare_reset(ex)
    assert ex.local_planner is original
    task.reset()
    assert task.state == "IDLE" and task._owner is None


def test_world_frame_clock_and_stale_response_are_not_accepted(api):
    task, ex, worker, _ = fake_task(api)
    with pytest.raises(ValueError):
        task.observe([], 1.0, world_token="other")
    with pytest.raises(ValueError):
        task.observe([], 1.0, world_token="original", frame="camera")
    with pytest.raises(ValueError):
        task.observe([], 0.5, world_token="original")
    worker.corrupt = True
    task.execute(ex)
    assert task.state == "BLOCKED" and task.reason == "stale_worker_identity"
    task, ex, worker, _ = fake_task(api)
    ex.world = SimpleNamespace()
    task.before_step(ex)
    assert task.state == "BLOCKED" and task.reason == "world_replaced"
    task, ex, worker, _ = fake_task(api)
    ex.elapsed_sim_time = 0.5
    task.before_step(ex)
    assert task.reason == "clock_reset"


def test_observation_expiry_brakes_before_control_can_continue(api):
    task, ex, worker, _ = fake_task(api)
    ex.elapsed_sim_time = 1.5
    from_cmd = SimpleNamespace(steer=0, acceleration=1)
    command = task.filter_command(ex, from_cmd, 0.05)
    assert task.state == "BLOCKED" and task.reason == "unknown_or_stale_observation"
    assert command.acceleration < 0


def test_new_obstacle_vetoes_command_before_next_replan(api):
    task, ex, worker, _ = fake_task(api)
    task.execute(ex)
    assert worker.busy
    task.observe([box(3, -0.5, 4, 0.5)], 1.0, world_token="original")
    command = task.filter_command(ex, SimpleNamespace(steer=0, acceleration=1), 0.05)
    assert task.state == "BLOCKED" and task.reason == "current_motion_obstructed"
    assert command.acceleration < 0 and worker.closed


def test_physical_state_must_also_be_stopped_at_handover(api):
    task, ex, worker, _ = fake_task(api)
    task.execute(ex)
    option = task.options[task.decision.option]
    solution = api.worker.solve_snapshot(api.scenario.worker_snapshot(option, "full"))
    ex.pm.ego_vehicle.x = option.entry_pose[0]
    moving = EgoState(x=option.entry_pose[0], y=0, theta=0, velocity=0.2, length=4.5, width=1.8)
    ex.world.get_ego_state = lambda: moving
    worker.busy = False
    worker.poll = lambda: api.worker.ComputeResult(
        task.request_id,
        task.generation,
        task.world_token,
        task.decision.option,
        task.decision.effort,
        0.5,
        "ready",
        solution,
    )
    task.execute(ex)
    assert ex.local_planner is task.approach
    assert task in ex.motion_holds
    assert any(e["event"] == "handover_rejected" for e in task.events)


def test_trained_diffusion_selects_actual_reverse_chain_winner(api):
    module = importlib.import_module(api.p.__name__ + ".planning.diffusion_scheduler")
    checkpoint = Path(__file__).resolve().parents[1] / "models/behavior_diffusion/d3pm.npz"
    scheduler = module.DiffusionComputeScheduler(
        api.schedule.RuntimeModel(fallback=1), checkpoint, seed=41
    )
    options = api.scenario.make_options("coarse_failure")
    scheduler.observe_options(options, [], length=4.5, width=1.8)
    decision = scheduler.choose([o.option for o in options], 0, 2, 100)
    selection = scheduler.last_selection
    assert selection["source"] == "diffusion"
    assert selection["denoising_steps"] == 12
    assert len(selection["chains"]) == scheduler.draws
    actions, _, mask, _ = module.action_inputs(
        [o.option for o in options], scheduler.geometry, [], scheduler.runtime, 0, 2, 100
    )
    winner = selection["winner"]
    action = actions[winner]
    assert mask[winner]
    assert (decision.option, decision.effort, decision.speed, decision.motion_mode) == (
        action.option,
        action.effort,
        action.speed,
        action.motion_mode,
    )
    assert winner == int(__import__("numpy").argmax(selection["proposal_votes"]))


def test_diffusion_fallback_is_explicit_and_unknown_geometry_stops(api):
    module = importlib.import_module(api.p.__name__ + ".planning.diffusion_scheduler")
    checkpoint = Path(__file__).resolve().parents[1] / "models/behavior_diffusion/d3pm.npz"
    scheduler = module.DiffusionComputeScheduler(
        api.schedule.RuntimeModel(), checkpoint, overhead_budget=1e-12
    )
    options = api.scenario.make_options()
    assert scheduler.choose([o.option for o in options], 0, 0, 100) is None
    scheduler.observe_options(options, [], length=4.5, width=1.8)
    assert scheduler.choose([o.option for o in options], 0, 0, 100) is not None
    assert scheduler.last_selection["source"] == "rule_fallback"
    assert scheduler.last_selection["fallback_reason"] == "inference_budget"
    with pytest.raises(ValueError, match="checkpoint kind"):
        scheduler.choose([o.option for o in options], 0, 0, 100, policy="classifier")


def test_trained_policy_runs_inside_avlite_and_finishes(api):
    module = importlib.import_module(api.p.__name__ + ".planning.diffusion_scheduler")
    checkpoint = Path(__file__).resolve().parents[1] / "models/behavior_diffusion/d3pm.npz"
    report = api.scenario.run_episode(
        api.schedule.RuntimeModel(fallback=1),
        policy="diffusion",
        scheduler_factory=lambda r: module.DiffusionComputeScheduler(r, checkpoint, seed=41),
    )
    assert report["state"] == "COMPLETE", report["reason"]
    assert report["collisions"] == report["boundary_violations"] == 0
    dispatches = [e for e in report["events"] if e["event"] == "dispatch"]
    assert dispatches and all(e["selector"]["source"] == "diffusion" for e in dispatches)
    assert all(e["selector"]["denoising_steps"] == 12 for e in dispatches)
    assert report["compute_distance"] > 0


def test_temporal_guidance_is_disabled_outside_training_deadlines(api):
    module = importlib.import_module(api.p.__name__ + ".planning.temporal_diffusion")
    root = Path(__file__).resolve().parents[1]
    scheduler = module.TemporalDiffusionScheduler(
        api.schedule.RuntimeModel(fallback=1),
        root / "models/behavior_diffusion/d3pm.npz",
        root / "models/behavior_usability/usability.npz",
        root / "models/behavior_usability/budgets.json",
    )
    options = api.scenario.make_options()
    scheduler.observe_options(options, [], length=4.5, width=1.8)
    assert scheduler.choose([o.option for o in options], 0, 2, 110, policy="adaptive_diffusion")
    selection = scheduler.last_selection
    assert selection["source"] == "unguided_diffusion"
    assert selection["temporal"]["outside_deadline_support"]
    assert selection["temporal"]["guidance_strength"] == 0
    assert selection["temporal"]["completion_probabilities"] is None
    assert selection["denoising_steps"] == 12


def test_fresh_outcome_protocol_is_disjoint_and_selected_before_execution(api):
    module = importlib.import_module(api.p.__name__ + ".scenarios.usability_data")
    first = module.fresh_protocol((2, 2, 2), 8127)
    assert first == module.fresh_protocol((2, 2, 2), 8127)
    assert first != module.fresh_protocol((2, 2, 2), 8128)
    ids = [r["id"] for r in first["records"]]
    assert len(set(ids)) == 6
    assert first["outcome_selection"] is False
    runtime = api.schedule.RuntimeModel(fallback=1)
    for record in first["records"]:
        option, obstacles = module.geometry_option(record, record["entry"], "bay")
        args = ([option.option], {"bay": option}, obstacles, runtime, 0, record["velocity"])
        _, _, _, choices = module.action_inputs(*args, 120, speeds=(0.6, 2))
        deadline = min(c.estimated_finish for c in choices) + record["deadline_margin"]
        _, _, mask, _ = module.action_inputs(*args, deadline, speeds=(0.6, 2))
        assert mask.any()


@pytest.mark.parametrize(
    "corruption", ["partial", "duplicate", "split", "label", "context", "unfinished"]
)
def test_completion_training_rejects_corrupt_or_partial_outcomes(api, corruption):
    import json

    module = importlib.import_module(api.p.__name__ + ".planning.usability_dataset")
    root = Path(__file__).resolve().parents[1]
    data = json.loads((root / "data/behavior_usability/outcomes.json").read_text())
    module.validate_outcomes(data)
    if corruption == "partial":
        data["records"].pop()
    elif corruption == "duplicate":
        data["records"].append(data["records"][0])
    elif corruption == "split":
        data["records"][0]["split"] = "test"
    elif corruption == "label":
        data["records"][0]["success"] = not data["records"][0]["success"]
    elif corruption == "context":
        data["records"][0]["features"][8] += 1
    else:
        data["complete"] = False
    with pytest.raises(ValueError):
        module.validate_outcomes(data)


def test_completion_ensemble_normalization_and_individual_predictions(api):
    import numpy as np

    module = importlib.import_module(api.p.__name__ + ".planning.usability")
    root = Path(__file__).resolve().parents[1]
    original = module.UsabilityModel.load(root / "models/behavior_usability/usability.npz")
    metadata = dict(
        original.metadata,
        schema=2,
        ensemble_seeds=[1, 2, 3],
        feature_center=[0.2] * 22,
        feature_scale=[0.5] * 22,
    )
    weights = {k: np.stack([v, v * 0.9, v * 1.1]) for k, v in original.weights.items()}
    model = module.UsabilityModel(weights, metadata)
    x = np.random.default_rng(9).normal(size=(5, 22)).astype(np.float32)
    reference = []
    for i in range(3):
        single = module.UsabilityModel({k: v[i] for k, v in weights.items()}, original.metadata)
        reference.append(single.predict((x - 0.2) / 0.5))
    np.testing.assert_allclose(model.predict_members(x), reference, atol=1e-6)
    np.testing.assert_allclose(model.predict(x), np.mean(reference, axis=0), atol=1e-6)
    with pytest.raises(ValueError, match="normalization"):
        module.UsabilityModel(weights, dict(metadata, feature_scale=[0] * 22))


def test_temporal_inference_overrun_holds_instead_of_reusing_stale_deadline(api):
    module = importlib.import_module(api.p.__name__ + ".planning.temporal_diffusion")
    root = Path(__file__).resolve().parents[1]
    scheduler = module.TemporalDiffusionScheduler(
        api.schedule.RuntimeModel(fallback=1),
        root / "models/behavior_diffusion/d3pm.npz",
        root / "models/behavior_usability/usability.npz",
        overhead_budget=1e-12,
    )
    options = api.scenario.make_options()
    scheduler.observe_options(options, [], length=4.5, width=1.8)
    assert scheduler.choose([o.option for o in options], 0, 2, 55) is None
    assert scheduler.last_selection["source"] == "stop"
    assert scheduler.last_selection["fallback_reason"] == "inference_budget"


def test_refined_diffusion_reports_posterior_decision_in_native_executor(api):
    import json

    import numpy as np

    module = importlib.import_module(api.p.__name__ + ".planning.diffusion_scheduler")
    root = Path(__file__).resolve().parents[1]
    checkpoint = root / "models/behavior_diffusion_refined/d3pm.npz"
    report = api.scenario.run_episode(
        api.schedule.RuntimeModel(fallback=1),
        policy="diffusion",
        deadline=55,
        scheduler_factory=lambda r: module.DiffusionComputeScheduler(r, checkpoint, seed=41),
    )
    assert report["state"] == "COMPLETE"
    assert report["collisions"] == report["boundary_violations"] == 0
    selectors = [e["selector"] for e in report["events"] if e["event"] == "dispatch"]
    assert selectors and all(s["selection_estimator"] == "posterior_mean" for s in selectors)
    for selection in selectors:
        assert selection["winner"] == int(np.argmax(selection["proposal_votes"]))
        assert sum(selection["sample_frequencies"]) == pytest.approx(1)
        assert selection["denoising_steps"] == 12
    model = module.CategoricalDenoiser.load(checkpoint)
    training = json.loads((checkpoint.parent / "training.json").read_text())
    assert model.digest == training["models"][training["selected"]["d3pm"]]["checkpoint_sha256"]
    prospective = json.loads(
        (root / "data/behavior_diffusion_prospective/dataset.json").read_text()
    )
    test_ids = set(prospective["splits"]["test"]["geometry_ids"])
    for split in ("train", "validation"):
        assert not test_ids & set(model.metadata["split_geometry_ids"][split]["geometry_ids"])


def test_rear_axle_solution_preserves_geometry_and_handover_guard(api):
    option = importlib.import_module(
        api.p.__name__ + ".scenarios.compute_carla"
    ).make_carla_options()[0]
    snapshot = api.scenario.worker_snapshot(option, "full")
    snapshot["rear_offset"] = 1.25
    solution = api.worker.solve_snapshot(snapshot)
    assert solution is not None and solution.rear_offset == 1.25
    planner = make_planner(api, option)
    with pytest.raises(ValueError, match="Unsupported"):
        planner.install_solution(option.request, solution, [], 1.0)
    assert planner.request is None
    planner.rear_offset = 1.25
    planner.install_solution(option.request, solution, [], 1.0)
    assert planner.export_solution() == solution
    # Collision checks remain on the full body, not only the rear axle.
    with pytest.raises(ValueError, match="current obstacle"):
        solution.validate(option.request, planner.pm.ego_vehicle, [box(16, 10, 18, 12)])
    for offset in (-1, float("nan"), snapshot["length"]):
        with pytest.raises(ValueError, match="rear axle"):
            api.worker.solve_snapshot(dict(snapshot, rear_offset=offset))


def test_rear_axle_solution_roundtrip_through_worker(api):
    option = importlib.import_module(
        api.p.__name__ + ".scenarios.compute_carla"
    ).make_carla_options()[0]
    snapshot = api.scenario.worker_snapshot(option, "full")
    snapshot["rear_offset"] = 1.25
    worker = api.worker.ParkingComputeWorker()
    try:
        worker.start(snapshot)
        result = None
        until = time.monotonic() + 20
        while result is None and time.monotonic() < until:
            time.sleep(0.02)
            result = worker.poll()
        assert result is not None and result.status == "ready", result
        assert result.solution.rear_offset == 1.25
    finally:
        worker.close()


def test_observed_goal_collision_skips_search_and_can_clear(api):
    task, ex, worker, _ = fake_task(api)
    task.options = {o.option.name: o for o in api.scenario.make_options()}
    task.observe([box(12, 7, 14, 9)], 1.0, world_token="original")
    assert set(task._goal_exclusions(ex.pm.ego_vehicle)) == {"bay_0"}
    task.execute(ex)
    assert worker.busy and worker.snapshot["option"] == "bay_1"
    assert any(e["event"] == "goal_rejected" for e in task.events)
    assert task.excluded == set()  # occupancy is not a permanent search failure
    task.observe([], 1.0, world_token="original")
    assert task._goal_exclusions(ex.pm.ego_vehicle) == {}


def test_goal_prefilter_checks_footprint_not_whole_bay(api):
    task, ex, _, _ = fake_task(api)
    # This touches the bay's side, outside the inflated vehicle footprint.
    task.observe([box(14.4, 7, 14.6, 9)], 1.0, world_token="original")
    assert task._goal_exclusions(ex.pm.ego_vehicle) == {}
    task.observe([box(12, 7, 14, 9)], 1.0, world_token="original")
    assert task._goal_exclusions(ex.pm.ego_vehicle)
    task.prefilter_goals = False
    assert task._goal_exclusions(ex.pm.ego_vehicle) == {}


def test_survival_forecast_distribution_and_export(api, tmp_path):
    import math

    import numpy as np

    m = importlib.import_module(api.p.__name__ + ".planning.execution_survival")
    model = m.ExecutionSurvivalModel(
        dict(schema=1, features=m.FEATURES),
        np.zeros(10),
        np.ones(10),
        np.r_[math.log(20), np.zeros(10)],
        0.3,
    )
    x = np.zeros((4, 10))
    p = model.cdf(x, [-1, 0, 20, 100])
    assert p[0] == p[1] == 0 and p[2] == pytest.approx(0.5)
    assert np.diff(p).min() >= 0 and p[-1] <= 1
    assert model.quantile(x)[0] == pytest.approx(20)
    assert model.quantile(x, 0.9)[0] > 20
    model.save(tmp_path / "model.json")
    loaded = m.ExecutionSurvivalModel.load(tmp_path / "model.json")
    np.testing.assert_allclose(loaded.cdf(x, 10), model.cdf(x, 10))
    assert len(loaded.digest) == 64
    with pytest.raises(ValueError):
        model.cdf(x, float("nan"))
    with pytest.raises(ValueError):
        model.quantile(x, 1)


def test_landmark_features_do_not_use_future_trace(api):
    import copy

    m = importlib.import_module(api.p.__name__ + ".scenarios.execution_survival")
    trial = dict(entries=[5], offsets=[(12, 11)], deadline=12)
    report = dict(
        state="BLOCKED",
        reason="mission_deadline",
        simulated_seconds=12.15,
        events=[
            dict(event="dispatch", time=0, effort="full"),
            dict(event="handover", time=1, option="bay_0"),
        ],
        trace=[dict(time=t, x=5 + t / 10, y=t / 20, yaw=0, speed=0.2) for t in range(1, 13)],
    )
    before = m.extract_landmarks(report, trial, interval=2)
    changed = copy.deepcopy(report)
    for sample in changed["trace"]:
        if sample["time"] > 5:
            sample["x"] += 100
    after = m.extract_landmarks(changed, trial, interval=2)
    assert [r["features"] for r in before if r["stamp"] <= 5] == [
        r["features"] for r in after if r["stamp"] <= 5
    ]
    assert all(not r["event"] and r["remaining"] == 12 - r["stamp"] for r in before)
    assert sum(r["weight"] for r in before) == pytest.approx(1)
    changed["reason"] = "physical_safety_violation"
    assert m.extract_landmarks(changed, trial) == []
    report["physics_contacts"] = [dict(other="vehicle")]
    assert m.extract_landmarks(report, trial) == []


def test_censored_likelihood_gradient_and_direction(api, monkeypatch):
    import numpy as np
    from scipy.optimize import approx_fprime

    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root / "tools"))
    spec = importlib.util.spec_from_file_location(
        "survival_fit_test", root / "tools/train_execution_survival.py"
    )
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    z = np.array([[1, 0.1], [1, 0.5], [1, -0.2]])
    args = (z, np.array([10.0, 30.0, 20.0]), np.array([True, False, True]), np.ones(3) / 3, 0.01)
    theta = np.array([3.0, 0.1, -0.5])
    _, gradient = m.objective(theta, *args)
    numerical = approx_fprime(theta, lambda t: m.objective(t, *args)[0], 1e-6)
    np.testing.assert_allclose(gradient, numerical, atol=2e-5)
    # A timeout means T > 30, not an observed completion at 30.
    short = m.objective(
        np.array([2.0, 0.0, -1.0]),
        np.ones((1, 2)),
        np.array([30.0]),
        np.array([False]),
        np.ones(1),
        0,
    )[0]
    long = m.objective(
        np.array([4.0, 0.0, -1.0]),
        np.ones((1, 2)),
        np.array([30.0]),
        np.array([False]),
        np.ones(1),
        0,
    )[0]
    assert long < short


def test_survival_monitor_observes_without_replacing_control(api):
    task, ex, _, _ = fake_task(api)
    task._handover_time = 0.0
    task._next_forecast = 0.0
    task._forecast_history = []
    task.decision = SimpleNamespace(option=next(iter(task.options)), effort="full")
    task.forecast_model = SimpleNamespace(
        forecast=lambda features, horizon: dict(
            deadline_probability=0.1, horizon=horizon, median_seconds=20, p90_seconds=30
        )
    )
    previous = ex.local_planner
    task._forecast_execution(ex)
    assert ex.local_planner is previous
    assert task.events[-1]["event"] == "completion_forecast"
    assert task.events[-1]["motion_policy_changed"] is False


def test_survival_rule_reserves_time_and_uses_same_forecast(api):
    import numpy as np

    root = Path(__file__).resolve().parents[1]
    m = importlib.import_module(api.p.__name__ + ".planning.survival_guidance")
    benchmark = importlib.import_module(api.p.__name__ + ".scenarios.compute_benchmark")
    options = benchmark.ParkingTrial.generate(300, "open").options()
    scheduler = m.SurvivalGuidedScheduler(
        api.schedule.RuntimeModel(fallback=1),
        root / "models/behavior_diffusion_refined/classifier.npz",
        root / "models/execution_survival/progress.json",
        rule=True,
        overhead_budget=1,
    )
    scheduler.observe_options(options, [], length=4.5, width=1.8)
    decision = scheduler.choose([o.option for o in options], 0, 0, 120, policy="classifier")
    selection = scheduler.last_selection
    assert decision is not None and selection["source"] == "survival_rule"
    probabilities = selection["survival"]["probabilities"]
    assert probabilities[selection["winner"]] == max(probabilities)
    assert selection["denoising_steps"] == 0
    assert selection["selection_estimator"] == "exact_risk_enumeration"
    scheduler.reserve = 10
    scheduler.choose([o.option for o in options], 0, 0, 120, policy="classifier")
    reduced = scheduler.last_selection["survival"]["probabilities"]
    assert np.all(np.array(reduced) <= np.array(probabilities) + 1e-6)
    scheduler.reserve = 120
    assert scheduler.choose([o.option for o in options], 0, 0, 120, policy="classifier") is None
    assert scheduler.last_selection["source"] == "stop"
    assert scheduler.last_selection["fallback_reason"] == "no_remaining_continuation_budget"


def test_execution_clock_tracks_slow_progress_and_preserves_prefix(api):
    m = importlib.import_module(api.p.__name__ + ".planning.execution_survival")
    clock = m.ExecutionClock()
    assert clock.update(0, 50)["rate"] == 1
    assert clock.update(5, 47.5)["ready"] is False
    measured = clock.update(10, 45)
    assert measured["ready"] and measured["rate"] == pytest.approx(0.5)
    assert clock.update(15, 42.5)["rate"] == pytest.approx(0.5)
    with pytest.raises(ValueError):
        clock.update(15, 42)
    with pytest.raises(ValueError):
        m.ExecutionClock(minimum_rate=0)
    stalled = m.ExecutionClock()
    for t in (0, 5, 10):
        estimate = stalled.update(t, 50)
    assert estimate["clipped"] and estimate["rate"] == pytest.approx(0.2)


def test_actuation_change_is_environment_only_and_keeps_braking(api):
    m = importlib.import_module(api.p.__name__ + ".scenarios.compute_carla")
    controls = []
    adapter = object.__new__(m.ComputeCarlaWorld)
    adapter.world = SimpleNamespace(
        get_settings=lambda: SimpleNamespace(fixed_delta_seconds=0.05), tick=lambda: None
    )
    adapter.api = SimpleNamespace(VehicleControl=lambda **kw: SimpleNamespace(**kw))
    adapter.vehicle = SimpleNamespace(
        get_control=lambda: SimpleNamespace(reverse=False), apply_control=controls.append
    )
    adapter.ego_state = SimpleNamespace(velocity=0)
    adapter.steer_limit = 0.7
    adapter._update = lambda: None
    adapter.simulation_time, adapter.actuation_scale = 0.0, 1.0
    adapter.actuation_events = [(0.05, 0.55)]
    adapter.environment_events = []
    cmd = SimpleNamespace(acceleration=3.0, steer=0)
    adapter.control_ego_state(cmd)
    assert controls[-1].throttle == 1
    assert not adapter.environment_events
    adapter.control_ego_state(cmd)
    assert controls[-1].throttle == 0.55 and cmd.acceleration == 3
    assert len(adapter.environment_events) == 1
    cmd.acceleration = -6
    adapter.control_ego_state(cmd)
    assert controls[-1].brake == 1 and controls[-1].throttle == 0
    assert len(adapter.environment_events) == 1


def test_censored_forecast_scores_keep_unknown_labels_unknown(api):
    import math

    import numpy as np

    m = importlib.import_module(api.p.__name__ + ".planning.execution_survival")
    data = importlib.import_module(api.p.__name__ + ".scenarios.execution_survival")
    model = m.ExecutionSurvivalModel(
        dict(schema=1, features=m.FEATURES),
        np.zeros(10),
        np.ones(10),
        np.r_[math.log(20), np.zeros(10)],
        0.3,
    )
    rows = [dict(features=[0.0] * 10, remaining=15, event=False, weight=1)]
    score = data.survival_scores(model, rows)
    assert "uncensored_mae" not in score
    assert score["known_horizon_brier"]["10"]["known"] == 1
    assert score["known_horizon_brier"]["20"]["unknown"] == 1
    assert score["known_horizon_brier"]["20"]["score"] is None
    slower = data.survival_scores(model, rows, rates=[0.5])
    assert slower["trajectory_weighted_nll"] < score["trajectory_weighted_nll"]
    with pytest.raises(ValueError):
        data.survival_scores(model, rows, rates=[0])


def test_survival_fallback_cannot_spend_reserved_suffix_time(api, monkeypatch):
    root = Path(__file__).resolve().parents[1]
    m = importlib.import_module(api.p.__name__ + ".planning.survival_guidance")
    benchmark = importlib.import_module(api.p.__name__ + ".scenarios.compute_benchmark")
    options = benchmark.ParkingTrial.generate(300, "open").options()
    scheduler = m.SurvivalGuidedScheduler(
        api.schedule.RuntimeModel(fallback=1),
        root / "models/behavior_diffusion_refined/classifier.npz",
        root / "models/execution_survival/progress.json",
        reserve_seconds=90,
        overhead_budget=1,
    )
    scheduler.observe_options(options, [], length=4.5, width=1.8)

    def timed_out(*args):
        raise TimeoutError("inference_budget")

    monkeypatch.setattr(scheduler, "_generate", timed_out)
    assert scheduler.choose([o.option for o in options], 0, 0, 120, policy="classifier") is None
    assert scheduler.last_selection["source"] == "stop"
    assert scheduler.last_selection["fallback_reason"] == "reserved_suffix_unavailable"
