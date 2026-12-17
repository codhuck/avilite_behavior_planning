"""Run the rule baseline through AVLite; save actions and physical checks."""

# ruff: noqa: E402 -- select the checkout before importing its strategies
if not __name__.startswith("avlite.plugins."):
    import argparse
    import hashlib
    import importlib
    import json
    import logging
    import math
    import sys
    import tempfile
    from pathlib import Path

    import numpy as np
    import yaml

    ROOT = Path(__file__).resolve().parents[1]
    if (ROOT.parent / "avlite/__init__.py").is_file():
        sys.path.insert(0, str(ROOT.parent))
    from _bootstrap import load_plugin
    from _sources import source_files
    from check_missions import create_stack
    from prepare_mission_profiles import prepare
    from shapely.geometry import Polygon

    plugin = load_plugin()
    scene = importlib.import_module(plugin.__name__ + ".scenarios.rule_behavior")
    policies = importlib.import_module(plugin.__name__ + ".planning.behavior_policy")
    skills_api = importlib.import_module(plugin.__name__ + ".execution.behavior_skills")
    tasks_api = importlib.import_module(plugin.__name__ + ".execution.behavior_task")

    def run_parking(profile_path, *, occupied_until=0.0, world_factory=None):
        """Use an existing surveyed parking fixture with the new behavior task."""
        profile = yaml.safe_load(Path(profile_path).read_text())
        settings = profile["plugins"]["avlite_behavior_hdmap"]
        mission = json.loads(Path(settings["mission_file"]).read_text())
        survey = json.loads(Path(settings["parking_scene_file"]).read_text())
        ex, _, _ = create_stack(profile_path)
        if world_factory is not None:
            ex.world = world_factory(ex)
        plugin.PluginSettings.decision_status_file = ""
        approach = np.asarray(mission["approach"][:2])
        start = np.array([ex.ego_state.x, ex.ego_state.y])
        route = scene.route_plan(np.linspace(start, approach, 81), speed=1)
        area = Polygon(survey["drivable"])
        ex.perception = scene.FixtureObservations(ex.pm)
        if world_factory is not None:
            # Publish an explicit synthetic observation through the normal
            # contract; BasicSim-only occupancy shortcuts remain disabled.
            plugin.PluginSettings.parking_simulator_obstacles = False
            parking_api = importlib.import_module(plugin.__name__ + ".execution.parking_task")

            class ParkingFixtureObservations(scene.FixtureObservations, abstract=True):
                def perceive(self, perception_model=None, sensors=None):
                    super().perceive(perception_model, sensors)
                    self.perception_model.parking_observation = parking_api.ParkingObservation(
                        tuple(
                            Polygon(a.get_bb_corners())
                            for a in self.perception_model.agent_vehicles
                        ),
                        self.perception_model.simulation_time,
                    )

            ex.perception = ParkingFixtureObservations(ex.pm)

        def context(ex):
            ego = ex.pm.ego_vehicle
            return policies.BehaviorContext(
                ex.elapsed_sim_time,
                getattr(ex.pm, "behavior_observed_at", -1),
                True,
                # Match the route skill's physical arrival tolerance. A tighter
                # trigger can incorrectly complete FOLLOW before requesting PARK.
                parking_requested=math.hypot(ego.x - approach[0], ego.y - approach[1]) < 0.8,
            )

        skills = skills_api.RouteBehaviorSkills(
            {"follow": route},
            area,
            context,
            road_rules=False,
            parking_type=mission["parking_type"],
            parking_space=mission["spaces"][0],
        )
        task = tasks_api.RuleBehaviorTask(skills, action_timeout=150)
        # Configure before startup; retain the fixture's physical parked cars.
        if world_factory is None:
            ex.task_runner.tasks[:] = [ex.task_runner.tasks[0], task]
        else:
            from avlite.c10_perception.c11_perception_model import AgentState

            ex.world.pm.agent_vehicles = [
                AgentState(agent_id=100 + i, **fields)
                for i, fields in enumerate(survey["demo_vehicles"])
            ]
            ex.task_runner.tasks[:] = [task]
        records = []
        blocking = None
        if occupied_until:
            from avlite.c10_perception.c11_perception_model import AgentState

            goal = survey["spaces"][mission["spaces"][0]]["goals"][mission["parking_type"]]
            blocking = AgentState(x=goal[0], y=goal[1], theta=goal[2], agent_id=500)
        try:
            for _ in range(3200):
                now = ex.elapsed_sim_time
                # Occupancy changes while approaching, never in the planner input as a schedule.
                occupied = blocking is not None and 2 <= now < occupied_until
                actors = [a for a in ex.world.pm.agent_vehicles if a is not blocking]
                if occupied:
                    actors.append(blocking)
                ex.world.pm.agent_vehicles = actors
                sync = getattr(ex.world, "sync_actors", None)
                if sync is not None:
                    sync(actors)
                before = Polygon(ex.ego_state.get_bb_corners())
                ex.step(
                    sim_dt=0.05,
                    perception_dt=0.05,
                    control_dt=0.05,
                    replan_dt=0.05,
                    pace_perception=False,
                    pace_replan=False,
                    pace_control=False,
                )
                ego = ex.ego_state
                body = before.union(Polygon(ego.get_bb_corners())).convex_hull
                collision = any(
                    body.intersects(Polygon(a.get_bb_corners())) for a in ex.world.pm.agent_vehicles
                )
                records.append(
                    dict(
                        time=ex.elapsed_sim_time,
                        x=ego.x,
                        y=ego.y,
                        speed=ego.velocity,
                        state=task.state,
                        reason=task.reason,
                        collision=collision,
                        outside=not area.covers(body),
                        occupied=occupied,
                        contacts=len(getattr(ex.world, "contacts", ())),
                    )
                )
                if task.state in {"BLOCKED", "CANCELLED", "COMPLETE"} or collision:
                    break
            actions = [r["action"] for r in task.history if r["state"] == "RUNNING"]
            expected = ["follow", "wait", "park"] if occupied_until else ["follow", "park"]
            checks = dict(
                completed=task.state == "COMPLETE",
                action_sequence=actions == expected,
                no_contacts=not any(r["collision"] or r["contacts"] for r in records),
                inside_area=not any(r["outside"] for r in records),
            )
            if occupied_until:
                parking_starts = [
                    h for h in task.history if h["state"] == "RUNNING" and h.get("action") == "park"
                ]
                checks["waited_for_free_bay"] = (
                    bool(parking_starts)
                    and any(
                        r["occupied"] and r["speed"] <= 0.02 and r["time"] > 12 for r in records
                    )
                    and all(h["time"] >= occupied_until for h in parking_starts)
                )
            return dict(
                mode=mission["parking_type"],
                state=task.state,
                reason=task.reason,
                passed=all(checks.values()),
                checks=checks,
                occupied_until=occupied_until,
                actions=actions,
                simulation_seconds=ex.elapsed_sim_time,
                collisions=sum(r["collision"] for r in records),
                boundary_violations=sum(r["outside"] for r in records),
                history=task.history,
                telemetry=records,
            )
        finally:
            ex.stop()

    def main():
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--output", type=Path, required=True)
        args = parser.parse_args()
        if args.output.exists():
            parser.error("Choose a new output directory")
        args.output.mkdir(parents=True)
        (args.output / "source_hashes.json").write_text(
            json.dumps(
                {
                    str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
                    for path in source_files(ROOT)
                },
                indent=2,
            )
        )
        logging.basicConfig(level=logging.ERROR)
        runs = [dict(case="wait-bypass-yield-resume", **scene.RuleBehaviorFixture().run())]
        with tempfile.TemporaryDirectory(prefix="avlite-rule-parking-") as directory:
            for profile in prepare(directory):
                runs.append(dict(case="approach-park", **run_parking(profile)))
        for row in runs:
            print(
                json.dumps({k: v for k, v in row.items() if k not in {"history", "telemetry"}}),
                flush=True,
            )
        result = dict(
            passed=all(r["passed"] for r in runs),
            scope="Controlled BasicSim integration; synthetic observations, stopped handovers",
            runs=runs,
        )
        (args.output / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False))
        raise SystemExit(0 if result["passed"] else 1)

    if __name__ == "__main__":
        main()
