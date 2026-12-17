"""Check the open-road speed governor separately from the original comparison."""

if not __name__.startswith("avlite.plugins."):
    import argparse
    import importlib
    import logging
    from dataclasses import asdict
    from pathlib import Path

    import numpy as np
    from audit_traffic_fork import evaluate, summarize, verify
    from check_correction_review import ROOT, backend, plugin, read, save, sha
    from check_multi_crossing import labels
    from check_traffic_fork import manifest, sample_times

    suite = importlib.import_module(plugin.__name__ + ".scenarios.fork_release")

    def record(lease, case, folder):
        sim = suite.ReleaseTrial(case)
        session = lease.session
        folder.mkdir(exist_ok=True)
        try:
            sim.attach(lease)
            times = sample_times(case)
            for _ in range(900):
                truth = labels(sim)
                r = sim.tick()
                car = sim.ex.ego_state
                r.update(labels=truth, body=[float(car.length), float(car.width), float(car.theta)])
                if r["pick"]:
                    times["decision"] = r["pick"]["time"]
                for name, t in times.items():
                    if abs(r["time"] - t) < 1e-6:
                        np.savez_compressed(folder / (name + ".npz"), **sim.raw)
                if (
                    r["collision"]
                    or r["contacts"]
                    or r["state"] in ("CANCELLED", "BLOCKED", "COMPLETE")
                ):
                    break
            tmp = folder / "drive.tmp"
            save(
                tmp,
                dict(
                    case=asdict(case),
                    version=session.version,
                    telemetry=sim.records,
                    collision_events=list(lease.bridge.contacts),
                ),
            )
            tmp.replace(folder / "drive.json")
            print(
                case.name,
                r["state"],
                round(r["time"], 2),
                max(abs(x["speed"]) for x in sim.records),
                flush=True,
            )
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

    def check_release(rows):
        count = 0
        for r in rows:
            gov = r["release_governor"]
            if gov is None:
                continue
            bound = max(0.0, 1.44 + 2 * (2.90 - gov["speed"]) - 0.40 * gov["rise"])
            verify(
                r["inside"]
                and not r["branch"]
                and r["limit"] is None
                and gov["rise"] >= 0
                and gov["bound"] == bound
                and r["sent_accel"] == min(gov["request"], bound),
                "Invalid release command",
            )
            count += gov["request"] > bound
        return count

    def audit(root, cases):
        verify(
            {p.parent.name for p in root.glob("*/drive.json")} == {c.name for c in cases},
            "Incomplete speed comparison",
        )
        results = []
        hashes = {}
        for c in cases:
            folder = root / c.name
            row = evaluate(root, c)
            row["limited"] = check_release(read(folder / "drive.json")["telemetry"])
            results.append(row)
            for f in folder.iterdir():
                if f.suffix in (".json", ".npz"):
                    hashes[str(f.relative_to(root))] = sha(f)
        total = summarize(results)
        save(
            root / "audit.json",
            dict(total=total, results=results, traces=hashes, manifest=sha(root / "manifest.json")),
        )
        print(total)
        verify(not total["failures"], "Physical constraint violated")
        verify(
            all(r["finish"] and r["road"] == "main" for r in results),
            "Different route or nonfinish",
        )
        verify(
            all(r["limited"] for r in results if r["method"] == "unpriced"), "Limiter not exercised"
        )

    def main():
        p = argparse.ArgumentParser(description=__doc__)
        p.add_argument("--output", type=Path, required=True)
        p.add_argument("--port", type=int, default=2290)
        p.add_argument("--audit-only", action="store_true")
        args = p.parse_args()
        logging.disable(logging.WARNING)
        root = args.output.resolve()
        cases = list(suite.cases())
        files = manifest()["files"]
        for f in (
            "scenarios/fork_release.py",
            "tools/check_fork_release.py",
            "tools/audit_traffic_fork.py",
        ):
            files[f] = sha(ROOT / f)
        meta = dict(cases=[asdict(c) for c in cases], files=files)
        spec = root / "manifest.json"
        if spec.exists():
            verify(read(spec) == meta, "Source or cases changed")
        elif args.audit_only:
            raise ValueError("Missing manifest")
        else:
            root.mkdir(parents=True, exist_ok=True)
            verify(not any(root.iterdir()), "Expected a fresh directory")
            save(spec, meta)
        if not args.audit_only:
            lease = backend.ChoiceCarlaSession(args.port)
            lease.session.spec.carla.no_rendering = False
            try:
                lease.start()
                for c in cases:
                    folder = root / c.name
                    if not (folder / "drive.json").exists():
                        record(lease, c, folder)
            finally:
                lease.close()
        audit(root, cases)

    if __name__ == "__main__":
        main()
