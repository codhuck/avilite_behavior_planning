"""Stress the interactive selector with a pedestrian pausing or turning mid-crossing."""

import argparse
import hashlib
import json
import sys
from contextlib import closing, nullcontext
from dataclasses import replace
from pathlib import Path

import numpy as np
from _bootstrap import load_plugin
from analyze_courses import export


class Interrupted:
    """Change one walker's schedule. Only the traffic generator sees this script."""

    def __init__(self, trial, kind, dt):
        self.family, self.seed, self.speed = trial.family, trial.seed, trial.speed
        self.trial, self.kind, self.lag = trial, kind, trial.lag
        self.index = next(i for i, o in enumerate(trial.traffic(0.0)) if o.pedestrian)
        self.start = next(
            i * dt for i in range(round(20 / dt)) if trial.traffic(i * dt)[self.index].y >= 1.2
        )
        self.original = trial.traffic(self.start)[self.index]

    def traffic(self, t):
        tracks = list(self.trial.traffic(t))
        lag = t - self.start
        if lag >= 0 and self.kind == "pause":
            tracks[self.index] = (
                replace(self.original, vy=0.0)
                if lag < 1.5
                else self.trial.traffic(t - 1.5)[self.index]
            )
        if lag >= 0 and self.kind == "reverse":
            y = self.original.y - lag * self.original.vy
            tracks[self.index] = replace(
                self.original, y=max(-6.4, y), vy=-self.original.vy if y > -6.4 else 0.0
            )
        return tuple(tracks)


def run(args):
    from avlite_coordination_demo.planning.recovery_diffusion import Refinement
    from avlite_coordination_demo.scenarios import recovery_study as api
    from avlite_coordination_demo.scenarios.recovery_carla import build
    from avlite_coordination_demo.scenarios.recovery_traffic import Traffic

    weights = np.asarray(json.loads(args.model.read_text())["weights"])
    rows = []
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    factory = (
        closing(build(args.port, args.course, feedback=True))
        if args.course
        else nullcontext(api.BasicRoad)
    )
    from recovery_worker import ModelWorker

    model = (
        closing(ModelWorker(args.diffusion_python, args.diffusion_root.resolve()))
        if args.mode == "guided_refresh"
        else nullcontext(None)
    )
    with factory as road, model as worker:
        root = Path(__file__).resolve().parents[1]
        sources = [
            "planning/recovery_choice.py",
            "planning/recovery_diffusion.py",
            "planning/recovery_window.py",
            "scenarios/recovery_traffic.py",
            "scenarios/recovery_study.py",
            "scenarios/recovery_carla.py",
            "tools/study_crossing_changes.py",
        ]
        protocol = dict(
            first=args.first,
            count=args.count,
            kinds=args.kinds,
            mode=args.mode,
            deadline=api.HORIZON,
            course=args.course,
            dt=api.DT,
            model=hashlib.sha256(args.model.read_bytes()).hexdigest(),
            sources={p: hashlib.sha256((root / p).read_bytes()).hexdigest() for p in sources},
            diffusion=worker.hashes if worker else None,
        )
        (output / "protocol.json").write_text(json.dumps(protocol, indent=2))
        if args.course:
            (output / "course.json").write_text(json.dumps(road.metadata, indent=2))
        for kind in args.kinds:
            for profile in ("following", "responsive"):
                for seed in range(args.first, args.first + args.count):
                    trial = Interrupted(api.Trial.generate("mixed", seed), kind, api.DT)
                    traffic = Traffic(trial, profile)
                    trace = []
                    refiner = Refinement(worker, args.mode, seed) if worker else None
                    try:
                        with closing(road(traffic)) as world:
                            result = api.drive(
                                traffic,
                                "interactive",
                                weights,
                                world,
                                trace=trace,
                                observe_until=30,
                                refiner=refiner,
                            )
                    finally:
                        if refiner:
                            refiner.stop("trial_end")
                    result["mode"] = args.mode
                    events = refiner.events if refiner else []
                    entry = next(
                        (
                            i * api.DT
                            for i, f in enumerate(traffic.inputs)
                            if f[0] >= trial.original.x - 2.65
                        ),
                        None,
                    )
                    cleared = next(
                        (
                            i * api.DT
                            for i in range(round(trial.start / api.DT), round(30 / api.DT))
                            if not -5.15 < trial.traffic(i * api.DT)[trial.index].y < 1.65
                        ),
                        None,
                    )
                    rows.append(
                        dict(
                            kind=kind,
                            profile=profile,
                            seed=seed,
                            mode=args.mode,
                            switches=result["changes"],
                            stopped=result["stopped"],
                            requests=len(events),
                            controls=sum(len(e["controls"]) for e in events),
                            late_requests=sum(
                                e.get("end") in ("prefix_late", "suffix_late") for e in events
                            ),
                            reason=result["reason"],
                            time=result["time"],
                            gap=result["min_gap"],
                            sensor=result["sensor"],
                            entry=entry,
                            clear=cleared,
                            early=int(entry is not None and (cleared is None or entry < cleared)),
                            yielded=int(
                                any(
                                    q["reason"] == "crossing" and q["t"] >= trial.start
                                    for q in trace
                                )
                            ),
                        )
                    )
                    record = dict(
                        result=result, trace=trace, ego_inputs=traffic.inputs, refinements=events
                    )
                    (output / f"{kind}-{profile}-{seed}.json").write_text(json.dumps(record))
                    export(output / "interruptions.csv", rows)
                    print(len(rows), kind, profile, seed, result["reason"], flush=True)


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    load_plugin()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--mode", choices=("interactive", "guided_refresh"), default="interactive")
    parser.add_argument("--diffusion-root", type=Path)
    parser.add_argument("--diffusion-python", type=Path)
    parser.add_argument("--first", type=int, default=421700)
    parser.add_argument("--count", type=int, default=30)
    parser.add_argument("--course", choices=("town03-67", "town04-45", "town05-37", "town05-38"))
    parser.add_argument("--port", type=int, default=2490)
    parser.add_argument(
        "--kinds",
        choices=("normal", "pause", "reverse"),
        nargs="+",
        default=["normal", "pause", "reverse"],
    )
    args = parser.parse_args()
    if args.mode == "guided_refresh" and not (args.diffusion_root and args.diffusion_python):
        parser.error("Specify --diffusion-root and --diffusion-python")
    if args.count <= 0 or len(set(args.kinds)) != len(args.kinds):
        parser.error("Expected a positive count and distinct conditions")
    run(args)
