"""Refit terminal timing on completed, audited drives from one executor configuration."""

if not __name__.startswith("avlite.plugins."):
    import argparse
    from dataclasses import asdict
    from pathlib import Path

    from audit_fork_outcomes import sustained_stop
    from check_fork_shadow import api, load_model, read, save, sha

    def samples(rows):
        """Take one observation per gate and drive, keeping paired stop/finish times."""
        stop = sustained_stop(rows)
        if stop is None or len(rows) < 3 or rows[-1]["time"] - stop < 0.1 - 1e-6:
            raise ValueError("Missing confirmed stop")
        points = {}
        for row in rows:
            for gate in row.get("forecast", {}).get("terminal", []):
                mark = gate["landmark"]
                if mark in points:
                    raise ValueError("Duplicate terminal gate")
                points[mark] = api.StopSample(
                    mark,
                    gate["distance"],
                    gate["speed"],
                    max(0.0, stop - row["time"]),
                    rows[-1]["time"] - row["time"],
                )
        if set(points) != set(api.LANDMARKS):
            raise ValueError("Incomplete terminal observations")
        return list(points.values())

    def calibrate(base, drives, output):
        manifest = read(drives / "manifest.json")
        inputs = {key: sha(base / key) for key in ("model.json", "stress.json")}
        if manifest["inputs"] != inputs:
            raise ValueError("Different source model")
        trials = read(drives / "results.json")["trials"]
        expected = {case["name"]: case for case in manifest["cases"]}
        if len(trials) != len(expected) or len(expected) < 10:
            raise ValueError("Need at least ten distinct, audited drives")
        stops, digests = [], {}
        for trial in trials:
            name = trial["name"]
            path = drives / name / "drive.json"
            drive = read(path)
            if drive["case"] != expected.pop(name, None) or sha(path) != trial["digest"]:
                raise ValueError("Drive identity or checksum changed")
            if not trial["finish"] or drive["collision_events"]:
                raise ValueError("Incomplete or colliding drive")
            stops.extend(samples(drive["telemetry"]))
            digests[name] = trial["digest"]
        model = load_model(base)
        api.ForkOutcomes(model.observations, stops, model.radii)
        data = read(base / "model.json")
        data["stops"] = [asdict(p) for p in stops]
        data["terminal_calibration"] = dict(inputs=inputs, drives=digests)
        output.mkdir(parents=True, exist_ok=False)
        save(output / "model.json", data)
        (output / "stress.json").write_bytes((base / "stress.json").read_bytes())

    if __name__ == "__main__":
        parser = argparse.ArgumentParser(description=__doc__)
        for flag in ("base", "drives", "output"):
            parser.add_argument("--" + flag, required=True, type=Path)
        args = parser.parse_args()
        calibrate(args.base, args.drives, args.output)
