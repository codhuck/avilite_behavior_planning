"""Run reference and sensor versions of the same CARLA traffic scripts."""

if not __name__.startswith("avlite.plugins."):
    import argparse
    import importlib
    import logging
    from dataclasses import asdict
    from pathlib import Path

    from check_correction_review import backend, plugin, save

    traffic = importlib.import_module(plugin.__name__ + ".scenarios.traffic_sensors")
    runner = importlib.import_module(plugin.__name__ + ".scenarios.runner")

    def trial(lease, case, source, path):
        f = traffic.TrafficTrial(case, source)
        session = lease.session
        try:
            f.attach(lease)
            for _ in range(300 if case.name == "both_blocked" else 1200):
                row = f.step()
                if (
                    row["contact"]
                    or row["outside"]
                    or row["state"] in ("COMPLETE", "BLOCKED", "CANCELLED")
                ):
                    break
            checks = traffic.evaluate(case, f.records)
            summary = dict(
                case=asdict(case),
                source=source,
                version=session.version,
                checks=checks,
                elapsed=row["time"],
                state=row["state"],
                passed=all(checks.values()),
                max_speed=max(r["speed"] for r in f.records),
                gap=min(r["gap"] for r in f.records if r["gap"] is not None),
            )
            save(path, dict(**summary, telemetry=f.records))
            print(
                path.stem,
                row["state"],
                row["time"],
                [k for k, v in checks.items() if not v],
                flush=True,
            )
            return summary
        finally:
            f.ex.stop()
            for actor in reversed(session.actors):
                if actor.is_alive:
                    if actor.type_id.startswith("sensor."):
                        actor.stop()
                    if not actor.destroy():
                        raise RuntimeError("Cannot clean up the test course")
            session.actors.clear()
            session.tick()

    def main():
        p = argparse.ArgumentParser(description=__doc__)
        p.add_argument("--port", type=int, default=2290)
        p.add_argument("--output", required=True, type=Path)
        p.add_argument("--cases", nargs="+", choices=traffic.EVENTS, default=traffic.EVENTS)
        p.add_argument("--speeds", nargs="+", type=int, choices=(3, 5), default=[3, 5])
        p.add_argument(
            "--sources",
            nargs="+",
            choices=("reference", "sensors"),
            default=["reference", "sensors"],
        )
        args = p.parse_args()
        for values in (args.cases, args.speeds, args.sources):
            if len(values) != len(set(values)):
                p.error("Duplicate experiment setting")
        logging.disable(logging.WARNING)
        args.output.mkdir(parents=True, exist_ok=False)
        cases = [
            traffic.Encounter(name, speed, 1 if speed == 3 else 3)
            for speed in args.speeds
            for name in args.cases
        ]
        identity = runner.source_identity()
        save(
            args.output / "manifest.json",
            dict(sources=args.sources, cases=[asdict(c) for c in cases], identity=identity),
        )
        lease = backend.ChoiceCarlaSession(args.port)
        lease.session.spec.carla.no_rendering = False
        results = []
        try:
            lease.start()
            for c in cases:
                for source in args.sources:
                    path = args.output / f"{c.name}-{c.speed}-{source}.json"
                    results.append(trial(lease, c, source, path))
        finally:
            lease.close()
        unchanged = identity["fingerprint"] == runner.source_identity()["fingerprint"]
        save(args.output / "results.json", dict(sources_unchanged=unchanged, results=results))
        if not unchanged or not all(r["passed"] for r in results):
            raise SystemExit(1)

    if __name__ == "__main__":
        main()
