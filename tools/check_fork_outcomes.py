"""Record a separate set of paired, fixed-policy CARLA trials for forecast evaluation."""

if not __name__.startswith("avlite.plugins."):
    import argparse
    import logging
    from dataclasses import asdict, replace
    from pathlib import Path

    from check_traffic_fork import backend, manifest, read, save, sha, suite, trial

    def cases():
        base = next(c for c in suite.cases() if c.name == "early-main")
        for key, settings in (
            ("rolling", dict(departure=0.0, cruise=1.55, deadline=27.0)),
            ("flow", dict(departure=0.0, cruise=2.65, side=-1)),
            ("release", dict(departure=5.75, cruise=2.2, deadline=29.0)),
            ("delay", dict(departure=8.25, cruise=1.75, preparation=1.25, side=-1, deadline=26.0)),
            ("queue", dict(departure=4.75, cruise=1.9, pause=4.2, deadline=31.0)),
            (
                "closure",
                dict(departure=6.5, cruise=2.3, obstruction=21.5, obstacle_at=4.5, side=-1),
            ),
            (
                "opens",
                dict(
                    departure=7.0,
                    cruise=2.0,
                    obstruction=22.5,
                    obstacle_at=4.75,
                    remove_at=13.0,
                    deadline=28.0,
                ),
            ),
            (
                "persistent",
                dict(departure=55.0, cruise=1.7, side=-1, preparation=0.75, deadline=25.0),
            ),
        ):
            for road in ("main", "branch"):
                yield replace(
                    base, **settings, name=f"new-{key}-{road}", strategy=road, split="prospective"
                )

    def main():
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--port", type=int, default=2290)
        parser.add_argument("--output", type=Path, required=True)
        args = parser.parse_args()
        root = args.output.resolve()
        root.mkdir(parents=True, exist_ok=True)
        spec = root / "manifest.json"
        meta = manifest()
        meta["cases"] = [asdict(c) for c in cases()]
        meta["files"]["tools/check_fork_outcomes.py"] = sha(Path(__file__))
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
            for case in cases():
                folder = root / case.name
                if (folder / "drive.json").exists():
                    if read(folder / "drive.json")["case"] != asdict(case):
                        raise ValueError("Wrong case in output")
                    continue
                trial(lease, case, folder)
        finally:
            lease.close()

    if __name__ == "__main__":
        main()
