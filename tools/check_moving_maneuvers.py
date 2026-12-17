"""Run moving handover integration trials inside AVLite, saving every outcome."""

if not __name__.startswith("avlite.plugins."):
    import argparse
    import hashlib
    import importlib
    import json
    import platform
    import sys
    import zipfile
    from pathlib import Path

    ROOT = Path(__file__).resolve().parents[1]
    if (ROOT.parent / "avlite/__init__.py").is_file():
        sys.path.insert(0, str(ROOT.parent))
    from _bootstrap import load_plugin

    def main():
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--output", type=Path, required=True)
        parser.add_argument(
            "--cases",
            nargs="+",
            default=[
                "clear",
                "lane_closure",
                "slower_rival",
                "closing_gap",
                "pedestrian",
                "stale_sensor",
            ],
        )
        parser.add_argument("--seeds", nargs="+", type=int, default=[101, 102, 103])
        parser.add_argument("--speeds", nargs="+", type=float, default=[6, 8, 10])
        parser.add_argument(
            "--efforts", nargs="+", choices=["coarse", "full"], default=["coarse", "full"]
        )
        parser.add_argument("--lead", type=float, default=2)
        args = parser.parse_args()
        plugin = load_plugin()
        api = importlib.import_module(plugin.__name__ + ".scenarios.moving_maneuver")
        if any(c not in api.CASES for c in args.cases):
            parser.error("Unknown case")
        if any(not 3 <= v <= 12 for v in args.speeds) or not 0.3 <= args.lead <= 5:
            parser.error("Unsupported speed or lead")
        if any(
            len(items) != len(set(items))
            for items in (args.cases, args.seeds, args.speeds, args.efforts)
        ):
            parser.error("Duplicate trial coordinates would overwrite outcomes")
        args.output.mkdir(parents=True, exist_ok=False)
        sources = {
            str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
            for folder in ("planning", "execution", "scenarios", "tools")
            for p in sorted((ROOT / folder).glob("*.py"))
        }
        core_root = Path(importlib.import_module("avlite").__file__).resolve().parent
        core_sources = {
            str(p.relative_to(core_root)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(core_root.rglob("*.py"))
        }
        protocol = dict(
            cases=args.cases,
            seeds=args.seeds,
            speeds=args.speeds,
            efforts=args.efforts,
            lead_seconds=args.lead,
            sources=sources,
            core_sources=core_sources,
            python=sys.version,
            platform=platform.platform(),
            hypothesis="Moving contracts reject unusable results and accept continuous ones",
            limitations=[
                "straight corridor",
                "kinematic physics",
                "geometric actor tracks",
                "no learned racing selector",
                "constant-velocity prediction",
                "one-shot task; no automatic recovery after braking",
            ],
        )
        (args.output / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
        with zipfile.ZipFile(args.output / "sources.zip", "w", zipfile.ZIP_DEFLATED) as archive:
            for name in sources:
                archive.write(ROOT / name, "plugin/" + name)
            for name in core_sources:
                archive.write(core_root / name, "avlite/" + name)
        reports = []
        for i, seed in enumerate(args.seeds):
            for case in args.cases:
                for speed in args.speeds:
                    efforts = (
                        args.efforts[i % len(args.efforts) :]
                        + args.efforts[: i % len(args.efforts)]
                    )
                    for effort in efforts:
                        name = f"{case}-{seed}-{speed:g}-{effort}.json"
                        attempt = dict(
                            case=case,
                            seed=seed,
                            speed=speed,
                            effort=effort,
                            lead=args.lead,
                            file=name,
                        )
                        (args.output / "in_flight.json").write_text(
                            json.dumps(attempt, indent=2) + "\n"
                        )
                        try:
                            report = api.run_trial(
                                case, seed=seed, speed=speed, effort=effort, lead=args.lead
                            )
                        except BaseException as error:
                            attempt.update(
                                error=type(error).__name__, message=str(error), completed=False
                            )
                            (args.output / "interruption.json").write_text(
                                json.dumps(attempt, indent=2) + "\n"
                            )
                            raise
                        (args.output / name).write_text(
                            json.dumps(report, indent=2, allow_nan=False) + "\n"
                        )
                        report.pop("trace")
                        report["file"] = name
                        reports.append(report)
                        print(
                            case,
                            seed,
                            speed,
                            effort,
                            report["success"],
                            report["reason"],
                            flush=True,
                        )
                        (args.output / "summary.json").write_text(
                            json.dumps(
                                dict(complete=False, protocol=protocol, reports=reports),
                                indent=2,
                                allow_nan=False,
                            )
                            + "\n"
                        )
        unchanged = all(
            hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest
            for name, digest in sources.items()
        )
        core_unchanged = all(
            hashlib.sha256((core_root / name).read_bytes()).hexdigest() == digest
            for name, digest in core_sources.items()
        )
        (args.output / "in_flight.json").unlink(missing_ok=True)
        (args.output / "summary.json").write_text(
            json.dumps(
                dict(
                    complete=True,
                    sources_unchanged=unchanged,
                    core_unchanged=core_unchanged,
                    protocol=protocol,
                    reports=reports,
                ),
                indent=2,
                allow_nan=False,
            )
            + "\n"
        )

    if __name__ == "__main__":
        main()
