"""Run the AVLite BasicSim review in a new, isolated directory."""

# AVLite discovers community modules recursively, including scripts in tools/.
if not __name__.startswith("avlite.plugins."):
    import argparse
    import itertools
    import json
    import math
    import os
    import subprocess
    import sys
    import tempfile
    from pathlib import Path

    ROOT = Path(__file__).resolve().parents[1]
    MODES = {
        "parallel": "mission-parallel",
        "forward": "mission-perpendicular_forward",
        "reverse": "mission-perpendicular_reverse",
        "race": "review-race",
        "road": "review-road",
    }

    def workspace(output):
        if output is None:
            logs = ROOT / "logs"
            logs.mkdir(exist_ok=True)
            return Path(tempfile.mkdtemp(prefix="review-", dir=logs))
        directory = output.expanduser().resolve()
        directory.mkdir(parents=True, exist_ok=False)
        return directory

    def environment(directory):
        # Set paths before AVLite is imported, including in profile generators.
        return dict(
            os.environ,
            AVLITE_CONFIG_DIR=str(directory / "profiles"),
            AVLITE_PLUGINS_DIR=str(directory / "plugins"),
            XDG_CONFIG_HOME=str(directory / "config"),
            XDG_DATA_HOME=str(directory / "data"),
        )

    def check_profile(config):
        plugins = config["c69_apps"]["c62_community_plugins"]
        if config["c40_execution"]["c40_bridge"] != "PlanningBasicSim" or plugins != {
            "avlite-behavior-hdmap": str(ROOT)
        }:
            raise ValueError("Expected PlanningBasicSim and this plugin checkout only")

    def check_parking(outcome):
        history = outcome["history"]
        states = [state for state, _ in itertools.groupby(row["state"] for row in history)]
        if (
            not outcome["passed"]
            or outcome["state"] != "COMPLETE"
            or outcome["collisions"]
            or states != ["APPROACH", "SETTLING", "SELECT_SPACE", "PARKING", "COMPLETE"]
        ):
            raise RuntimeError("Parking review failed. Check parking.json.")

        for row in history:
            expected = (
                "ParkingPlanner"
                if row["state"] in {"PARKING", "COMPLETE"}
                else "ReferencePathPlanner"
            )
            if row.get("planner") != expected:
                raise RuntimeError(
                    f"Unexpected active planner during {row['state']}. Check parking.json."
                )
        switch = next(row for row in history if row["state"] == "PARKING")
        if switch.get("reason") != "parking_path_accepted" or not switch.get("space"):
            raise RuntimeError("No accepted parking path at handover. Check parking.json.")
        for key in ("ego_speed_mps", "world_speed_mps"):
            speed = switch.get(key)
            if type(speed) not in (int, float) or not math.isfinite(speed) or abs(speed) > 0.02:
                raise RuntimeError(f"Standstill not confirmed by {key}. Check parking.json.")
        return switch

    def run(directory, gui):
        env = environment(directory)
        profiles = Path(env["AVLITE_CONFIG_DIR"])
        profile = MODES[gui or "parallel"]

        def invoke(*args):
            subprocess.run([sys.executable, *args], cwd=ROOT, env=env, check=True)

        print(f"Review directory: {directory}", flush=True)
        if gui in ("race", "road"):
            invoke(
                "tools/prepare_coordinator_profile.py",
                "--mode",
                gui,
                "--output",
                profiles / f"{profile}.yaml",
            )
        else:
            invoke("tools/prepare_mission_profiles.py", "--output-dir", profiles)
        import yaml

        path = profiles / f"{profile}.yaml"
        config = yaml.safe_load(path.read_text())
        check_profile(config)
        if gui:
            if gui != "race":
                config["plugins"]["p60_visualizer_tk"] = {
                    "p67_show_local_global_view": True,
                    "p67_show_local_frenet_view": False,
                    "p66_xy_zoom": 45.0 if gui == "road" else 22.0,
                }
                if gui != "road":
                    config["plugins"]["p60_visualizer_tk"]["p67_plot_sashes"] = {
                        "LocalGlobalPlot": 0.64,
                        "MissionReviewPlot": 0.36,
                    }
                path.write_text(yaml.safe_dump(config, sort_keys=False))
            if (ROOT.parent / "avlite/__init__.py").is_file():
                env["PYTHONPATH"] = os.pathsep.join(
                    filter(None, (str(ROOT.parent), env.get("PYTHONPATH")))
                )
            (profiles / "startup_profile").write_text(profile + "\n")
            print(f"AVLite profile: {profile}. Click Start.", flush=True)
            if gui == "race":
                invoke("-m", "avlite")
            else:
                invoke("tools/_review_gui.py")
            return

        road = directory / "urban"
        route = "data/scenarios/stops-light-and-crossing.yaml"
        try:
            invoke(
                "tools/run_scenarios.py",
                "run",
                route,
                "--strategy",
                "road-tree",
                "--seed",
                "0",
                "--output",
                road,
            )
        finally:
            if (road / "report.html").is_file():
                print(f"Replay: {(road / 'report.html').as_uri()}", flush=True)
        result = json.loads((road / "result.json").read_text())
        metrics = result["metrics"]
        if not (
            result["passed"]
            and result["strategy"] == "road-tree"
            and metrics["completed"]
            and metrics["stop_sign_passages"] == 2
            and not any(
                metrics[key]
                for key in (
                    "stop_sign_violations",
                    "red_light_entries",
                    "occupied_crossing_entries",
                    "collisions",
                )
            )
        ):
            raise RuntimeError("Urban review failed. Check urban/result.json.")
        parking = directory / "parking.json"
        invoke("tools/check_mission_profile.py", "--profile", profile, "--output", parking)
        switch = check_parking(json.loads(parking.read_text()))
        print(
            f"Handover at {switch['time']:.2f} s  ReferencePathPlanner → {switch['planner']}  "
            f"ego {switch['ego_speed_mps']:.3f} m/s, world {switch['world_speed_mps']:.3f} m/s"
        )
        print("PASS  Urban route with two STOP signs and parallel parking in AVLite BasicSim.")

    def main():
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument(
            "--gui",
            choices=MODES,
            help="Open one profile in the AVLite GUI instead of running the two offline checks",
        )
        parser.add_argument("--output", type=Path, help="New directory (default: logs/review-*)")
        args = parser.parse_args()
        try:
            run(workspace(args.output), args.gui)
        except FileExistsError as exc:
            parser.error(f"Choose a new directory: {exc.filename}")
        except subprocess.CalledProcessError as exc:
            raise SystemExit(exc.returncode) from exc

    if __name__ == "__main__":
        main()
