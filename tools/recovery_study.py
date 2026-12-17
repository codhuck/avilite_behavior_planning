"""Train, freeze and execute paired AVLite behavior comparisons."""

if __name__ == "__main__":
    import argparse
    import csv
    import hashlib
    import json
    import multiprocessing
    import os
    import sys
    from concurrent.futures import ProcessPoolExecutor
    from pathlib import Path

    import numpy as np
    from _bootstrap import load_plugin

    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root.parent))
    load_plugin()
    from avlite_coordination_demo.planning.recovery_choice import BASE_MODES, MODES
    from avlite_coordination_demo.planning.recovery_diffusion import VARIANTS, Refinement
    from avlite_coordination_demo.scenarios import recovery_study as api
    from avlite_coordination_demo.scenarios.recovery_carla import COURSES, build
    from avlite_coordination_demo.scenarios.recovery_traffic import PROFILES, Traffic

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("backend", choices=("fit", "basic", "carla"))
    p.add_argument("output", type=Path)
    p.add_argument("--model", type=Path)
    p.add_argument("--count", type=int, default=4)
    p.add_argument("--first", type=int, default=30000)
    p.add_argument("--modes", nargs="+", choices=(*MODES, *VARIANTS), default=list(BASE_MODES))
    p.add_argument("--families", nargs="+", choices=api.ALL_FAMILIES, default=list(api.FAMILIES))
    p.add_argument("--traffic", choices=PROFILES, default="script")
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--speed-feedback", action="store_true")
    p.add_argument("--port", type=int, default=2490)
    p.add_argument("--course", choices=COURSES, default="legacy")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--diffusion-root", type=Path)
    p.add_argument("--diffusion-python", type=Path)
    a = p.parse_args()
    if a.speed_feedback and a.backend != "carla":
        p.error("Speed feedback is specific to the CARLA adapter")
    compare_paths = bool(set(a.modes).intersection(VARIANTS))
    if compare_paths and (a.backend == "fit" or not a.diffusion_root or not a.diffusion_python):
        p.error("Path comparison requires --diffusion-root and --diffusion-python")
    if a.course != "legacy" and (a.backend != "carla" or a.families != ["mixed"]):
        p.error("Named courses require carla and --families mixed")
    if a.traffic != "script" and (a.families != ["mixed"] or a.backend == "fit"):
        p.error("Use --families mixed for reactive traffic")
    out = a.output
    if (
        a.count <= 0
        or a.workers < 0
        or any(len(set(group)) != len(group) for group in (a.modes, a.families))
    ):
        p.error("Invalid matrix")
    if a.backend != "fit" and (not a.model or a.count > 100):
        p.error("Need --model and at most 100 trials per family")
    out.mkdir(parents=True, exist_ok=a.resume)
    if a.backend == "fit":
        fitted, rows = api.fit(a.count)
        (out / "model.json").write_text(json.dumps(fitted, indent=2))
        np.savez_compressed(out / "training.npz", rows=rows)
        print(fitted["samples"])
        sys.exit()
    model = json.loads(a.model.read_text())
    if a.first < 1000 + model["train_count"] or model["features"] != list(api.FEATURES):
        p.error("Overlapping seed range or incompatible model")
    weights = np.array(model["weights"])
    protocol = dict(
        backend=a.backend,
        traffic=a.traffic,
        first=a.first,
        count=a.count,
        families=a.families,
        modes=a.modes,
        workers=a.workers,
        goal=api.GOAL,
        timeout=api.HORIZON,
        sources={
            str(f.relative_to(root)): hashlib.sha256(f.read_bytes()).hexdigest()
            for f in sorted(root.glob("*/recovery_*.py"))
        },
        model_sha=hashlib.sha256(a.model.read_bytes()).hexdigest(),
    )
    path = out / "protocol.json"
    factory = api.BasicRoad
    pool = None
    results = []
    worker = None
    try:
        if compare_paths:
            from recovery_worker import ModelWorker

            worker = ModelWorker(a.diffusion_python, a.diffusion_root.resolve())
            protocol["diffusion_sha"] = worker.hashes
        if a.backend == "carla":
            factory = build(a.port, a.course, feedback=a.speed_feedback)
            protocol["speed_feedback"] = a.speed_feedback
            protocol["course"] = factory.metadata
        if path.exists() and json.loads(path.read_text()) != protocol:
            raise ValueError("Cannot resume a changed protocol")
        path.write_text(json.dumps(protocol, indent=2))
        if a.workers:
            pool = ProcessPoolExecutor(
                a.workers, mp_context=multiprocessing.get_context("spawn"), initializer=load_plugin
            )
            for job in [pool.submit(os.getpid) for _ in range(a.workers)]:
                job.result(timeout=45)
        for k in range(a.count):
            for j, family in enumerate(a.families):
                tr = api.Trial.generate(
                    family,
                    a.first + 100 * min(api.ALL_FAMILIES.index(family), len(api.FAMILIES)) + k,
                )
                digest = tr.digest()
                for offset in range(len(a.modes)):
                    mode = a.modes[(offset + j + k) % len(a.modes)]
                    path = out / f"{family}-{tr.seed}-{mode}.json"
                    if not path.exists():
                        drivers = tr if a.traffic == "script" else Traffic(tr, a.traffic)
                        trial = factory(drivers)
                        trace = []
                        try:
                            refiner = (
                                Refinement(worker, mode, tr.seed) if mode in VARIANTS else None
                            )
                            result = api.drive(
                                drivers,
                                "interactive" if refiner else mode,
                                weights,
                                trial,
                                pool,
                                trace,
                                refiner=refiner,
                            )
                            result["mode"] = mode
                            events = refiner.events if refiner else []
                            if compare_paths:
                                result.update(
                                    requests=len(events),
                                    released=sum("released" in e for e in events),
                                    controls=sum(len(e["controls"]) for e in events),
                                    nfe=sum(e["nfe"] for e in events),
                                )
                            result["traffic_sha"] = digest
                            if a.backend == "carla":
                                result["course"] = a.course
                        finally:
                            trial.close()
                            if refiner:
                                refiner.stop("trial_end")
                        tmp = path.with_suffix(".tmp")
                        tmp.write_text(
                            json.dumps(
                                dict(
                                    result=result,
                                    **(dict(refinements=events) if compare_paths else {}),
                                    **(dict(demands=trial.demands) if a.speed_feedback else {}),
                                    trace=trace,
                                    ego_inputs=getattr(drivers, "inputs", None),
                                ),
                                allow_nan=False,
                            )
                        )
                        os.replace(tmp, path)
                    result = json.loads(path.read_text())["result"]
                    assert result["traffic_sha"] == digest
                    results.append(result)
                    if a.backend == "carla" or len(results) % 100 == 0:
                        print(
                            len(results),
                            path.stem,
                            result["reason"],
                            round(result["time"], 2),
                            flush=True,
                        )
    finally:
        if worker:
            worker.close()
        if pool:
            pool.shutdown()
        if a.backend == "carla" and factory is not api.BasicRoad:
            factory.close()
    with open(out / "runs.csv", "w") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    from collections import Counter

    for m in a.modes:
        print(m, Counter(r["reason"] for r in results if r["mode"] == m))
