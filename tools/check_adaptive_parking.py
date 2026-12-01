"""Run adaptive parking skills through AVLite and BasicSim vehicle dynamics."""

# ruff: noqa: E402 -- load the selected checkout before its registered strategies
if not __name__.startswith("avlite.plugins."):
    import argparse
    import copy
    import json
    import sys
    import tempfile
    from dataclasses import replace
    from pathlib import Path

    ROOT = Path(__file__).resolve().parents[1]
    if (ROOT.parent / "avlite/__init__.py").is_file():
        sys.path.insert(0, str(ROOT.parent))
    from avlite.c10_perception.c11_perception_model import AgentState
    from avlite.c40_execution.c49_settings import ExecutionSettings
    from check_missions import create_stack, plugin, prepare
    from shapely.geometry import Polygon

    def run_case(profile, *, occupied_first=False):
        saved = plugin.PluginSettings.model_dump()
        saved_execution = ExecutionSettings.model_dump()
        ex = None
        collisions = boundary_violations = 0
        telemetry = []
        try:
            ex, approach, _ = create_stack(profile)
            scene = approach.parking.parking_spaces()
            area = Polygon(scene["drivable"])

            def record(phase):
                nonlocal collisions, boundary_violations
                ego = ex.world.get_ego_state()
                body = Polygon(ego.get_bb_corners())
                collisions += int(
                    any(
                        body.intersects(Polygon(agent.get_bb_corners()))
                        for agent in ex.world.pm.agent_vehicles
                    )
                )
                boundary_violations += int(not area.covers(body))
                telemetry.append(
                    dict(
                        time=float(ex.elapsed_sim_time),
                        phase=phase,
                        x=float(ego.x),
                        y=float(ego.y),
                        theta=float(ego.theta),
                        speed=float(ego.velocity),
                    )
                )

            for _ in range(1200):
                ex.step(sim_dt=0.05, control_dt=0.05, replan_dt=0.05)
                record(approach.state)
                if approach.state in {"PARKING", "BLOCKED"}:
                    break
            if approach.state != "PARKING":
                raise RuntimeError(f"Approach failed: {approach.state}: {approach.reason}")
            # Stop at the surveyed handover pose. The new adapter constructs
            # and validates its own path; it does not reuse a completed manoeuvre.
            ex.stop()
            ex.release_motion(approach)
            action = plugin.MissionAction(
                "park",
                "execute",
                100,
                ("success", "failure"),
                goal="parked",
                target=approach.space,
                strategy=approach.spec.parking_type,
            )
            actions = (action,)
            if occupied_first:
                blocked = copy.deepcopy(scene["spaces"][approach.space])
                blocked["bay"] = [[x + 12, y] for x, y in blocked["bay"]]
                blocked["goals"] = {
                    key: [x + 12, y, theta] for key, (x, y, theta) in blocked["goals"].items()
                }
                scene["spaces"]["occupied_bay"] = blocked
                Path(plugin.PluginSettings.parking_scene_file).write_text(json.dumps(scene))
                x, y, theta = blocked["goals"][action.strategy]
                ex.world.pm.add_agent_vehicle(AgentState(x=x, y=y, theta=theta))
                actions = (
                    replace(action, name="try_occupied", target="occupied_bay", duration=1),
                    action,
                )
            # A deliberately simple hand-specified prior for adapter validation.
            # Learning and dependent failure hypotheses are tested separately.
            model = plugin.MissionModel(
                ("available",), (1.0,), actions, (((0.99, 0.01),),) * len(actions)
            )
            task = plugin.AdaptiveMissionTask()
            task.configure(
                ex,
                plugin.ContingentTaskPlanner(model, ("parked",)),
                plugin.ParkingMissionSkills(),
                ex.elapsed_sim_time + 105,
            )
            ex.task_runner.tasks[:] = [task]
            for _ in range(2101):
                ex.step(sim_dt=0.05, control_dt=0.05, replan_dt=0.05)
                record(task.state)
                if task.state in {"COMPLETE", "BLOCKED"}:
                    break
            outcomes = [(r["action"], r["outcome"]) for r in task.history if "outcome" in r]
            expected = (
                [("try_occupied", "failure"), ("park", "success")]
                if occupied_first
                else [("park", "success")]
            )
            passed = (
                task.state == "COMPLETE"
                and task.completed == {"parked"}
                and abs(ex.world.get_ego_state().velocity) <= 0.02
                and outcomes == expected
                and collisions == boundary_violations == 0
            )
            return dict(
                backend="avlite_basicsim",
                mode=action.strategy,
                occupied_first=occupied_first,
                passed=passed,
                state=task.state,
                reason=task.reason,
                collisions=collisions,
                boundary_violations=boundary_violations,
                completed=sorted(task.completed),
                history=task.history,
                telemetry=telemetry,
                observation_source="simulator_obstacles",
                model_source="hand_specified_adapter_test",
            )
        finally:
            if ex is not None:
                ex.stop()
            for key, value in saved.items():
                setattr(plugin.PluginSettings, key, value)
            for key, value in saved_execution.items():
                setattr(ExecutionSettings, key, value)

    def main():
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--output", required=True, type=Path)
        args = parser.parse_args()
        args.output.mkdir(parents=True, exist_ok=False)
        with tempfile.TemporaryDirectory(prefix="adaptive-parking-") as directory:
            profiles = prepare(Path(directory) / "profiles")
            results = [run_case(profile) for profile in profiles]
            results.append(run_case(profiles[0], occupied_first=True))
        (args.output / "report.json").write_text(
            json.dumps(results, indent=2, allow_nan=False) + "\n"
        )
        for result in results:
            print(
                result["mode"],
                "occupied_first=" + str(result["occupied_first"]),
                result["state"],
                "passed=" + str(result["passed"]),
            )
        if not all(r["passed"] for r in results):
            raise SystemExit(1)

    if __name__ == "__main__":
        main()
