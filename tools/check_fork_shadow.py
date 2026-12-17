"""Check the frozen ETA model online against a second series of new CARLA trials."""

if not __name__.startswith("avlite.plugins."):
    import argparse
    import logging
    import math
    from dataclasses import asdict, replace
    from pathlib import Path

    import numpy as np
    from audit_fork_outcomes import api, scene
    from check_traffic_fork import (
        ROOT,
        backend,
        labels,
        manifest,
        read,
        sample_times,
        save,
        sha,
        suite,
    )

    def calibration(rows):
        """Order statistic of the worst absolute error in each calibration pair."""
        radii = {}
        for name, actual in (("finish", "actual_s"), ("clearance", "clearance_s")):
            scores = {}
            for row in rows:
                if row["split"] != "stress":
                    raise ValueError("Only archived stress routes may calibrate the interval")
                if row.get(actual) is None:
                    continue
                estimate = row["actions"][row["road"]][name + "_s"]
                if estimate is None:
                    continue
                key = row["name"].rsplit("-", 1)[0]
                scores[key] = max(scores.get(key, 0), abs(row[actual] - estimate["median"]))
            rank = math.ceil(0.8 * (1 + len(scores)))
            if rank <= len(scores):
                radii[name] = sorted(scores.values())[rank - 1]
        return radii

    def load_model(folder):
        data = read(folder / "model.json")
        radii = calibration(read(folder / "stress.json")["trials"])
        return api.ForkOutcomes(
            [api.Observation(**x) for x in data["observations"]],
            [api.StopSample(**x) for x in data["stops"]],
            radii,
        )

    def checks():
        base = next(c for c in suite.cases() if c.name == "early-main")
        for label, params in (
            ("coast", dict(departure=0.0, cruise=1.95, deadline=25.0, side=-1)),
            ("brake", dict(departure=4.5, cruise=2.25, pause=1.25, deadline=30.0)),
            (
                "reopen",
                dict(
                    departure=6.0,
                    cruise=1.9,
                    obstruction=21.0,
                    obstacle_at=4.25,
                    remove_at=11.5,
                    deadline=29.0,
                    side=-1,
                ),
            ),
            ("hold", dict(departure=9.0, cruise=2.4, preparation=1.5, deadline=27.0)),
        ):
            for road in ("main", "branch"):
                yield replace(
                    base, **params, name=f"live-{label}-{road}", strategy=road, split="live"
                )

    def trial(lease, case, folder, model):
        folder.mkdir(exist_ok=True)
        sim = scene.ForecastTrial(case, model)
        session = lease.session
        try:
            sim.attach(lease)
            times = sample_times(case)
            for _ in range(900):
                # Labels refer to the previous physics tick seen by the rig.
                truth = labels(sim)
                r = sim.tick()
                r["labels"] = truth
                if r["pick"] and r["pick"]["time"] == r["time"]:
                    np.savez_compressed(folder / "decision.npz", **sim.raw)
                car = sim.ex.ego_state
                r["body"] = [float(car.length), float(car.width), float(car.theta)]
                for name, at in times.items():
                    if abs(r["time"] - at) < 1e-6:
                        np.savez_compressed(folder / (name + ".npz"), **sim.raw)
                if (
                    r["collision"]
                    or r["contacts"]
                    or r["state"] in ("BLOCKED", "CANCELLED", "COMPLETE")
                ):
                    break
            result = dict(
                case=asdict(case),
                version=session.version,
                telemetry=sim.records,
                collision_events=list(lease.bridge.contacts),
            )
            tmp = folder / "drive.tmp"
            save(tmp, result)
            tmp.replace(folder / "drive.json")
            count = sum("forecast" in row for row in sim.records)
            print(case.name, r["state"], round(r["time"], 2), count, flush=True)
        finally:
            sim.ex.stop()
            for actor in reversed(session.actors):
                if actor.is_alive:
                    if actor.type_id.startswith("sensor."):
                        actor.stop()
                    if not actor.destroy():
                        raise RuntimeError("Actor cleanup failed")
            session.actors.clear()
            session.tick()

    def main():
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--port", type=int, default=2290)
        parser.add_argument("--output", type=Path, required=True)
        parser.add_argument("--validation", type=Path, required=True)
        args = parser.parse_args()
        model = load_model(args.validation)
        root = args.output.resolve()
        root.mkdir(parents=True, exist_ok=True)
        spec = root / "manifest.json"
        meta = manifest()
        meta["cases"] = [asdict(c) for c in checks()]
        meta["radii"] = model.radii
        meta["inputs"] = {key: sha(args.validation / key) for key in ("model.json", "stress.json")}
        for path in (
            "tools/check_fork_shadow.py",
            "planning/fork_outcomes.py",
            "scenarios/fork_outcomes.py",
        ):
            meta["files"][path] = sha(ROOT / path)
        if spec.exists():
            if read(spec) != meta:
                raise ValueError("Recording protocol changed")
        elif any(root.iterdir()):
            raise ValueError("Use an empty directory")
        else:
            save(spec, meta)
        logging.disable(logging.WARNING)
        lease = backend.ChoiceCarlaSession(args.port)
        lease.session.spec.carla.no_rendering = False
        try:
            lease.start()
            for case in checks():
                folder = root / case.name
                if (folder / "drive.json").exists():
                    if read(folder / "drive.json")["case"] != asdict(case):
                        raise ValueError("Wrong case in output")
                    continue
                trial(lease, case, folder, model)
        finally:
            lease.close()

    if __name__ == "__main__":
        main()
