"""Run a locked development replay or a paired crossing study in CARLA."""

import argparse
import hashlib
import json
import sys
from contextlib import closing, nullcontext
from dataclasses import replace
from pathlib import Path

import numpy as np
from _bootstrap import load_plugin
from recovery_worker import ModelWorker
from study_crossing_changes import Interrupted

DEVELOPMENT = {"town03-67": 421700, "town05-37": 421700, "town04-45": 527200, "town05-38": 527200}
# Keep additional roads local to the study. Historical audits enumerate COURSES.
NEW = {
    "town04-22": ("Town04", 22, -3, 350),
    "town04-23": ("Town04", 23, -3, 350),
    "town06-40": ("Town06", 40, -4, 350),
}
MODES = ("tree", "replan", "paced", "outlook", "guided")
KINDS = ("normal", "pause", "reverse", "median", "hesitate", "turn")
PROFILES = ("following", "responsive")


class Crossing(Interrupted):
    """One pedestrian. Only the simulator gets the walking schedule."""

    def __init__(self, trial, kind, dt):
        if kind not in KINDS:
            raise ValueError(kind)
        super().__init__(trial, kind, dt)
        if kind in ("median", "hesitate", "turn"):
            threshold = {"median": -1.75, "hesitate": -3.4, "turn": -0.5}[kind]
            self.start = next(
                i * dt
                for i in range(round(20 / dt))
                if trial.traffic(i * dt)[self.index].y >= threshold
            )
            self.original = trial.traffic(self.start)[self.index]

    def traffic(self, t):
        if t < self.start or self.kind not in ("median", "hesitate", "turn"):
            return super().traffic(t)
        tracks = list(self.trial.traffic(t))
        pause = {"median": 1.0, "hesitate": 1.8, "turn": 0.75}[self.kind]
        if t - self.start < pause:
            walker = replace(self.original, vy=0.0)
        elif self.kind == "turn":
            y = self.original.y - (t - self.start - pause) * self.original.vy
            walker = replace(
                self.original, y=max(-6.4, y), vy=-self.original.vy if y > -6.4 else 0.0
            )
        else:
            walker = self.trial.traffic(t - pause)[self.index]
        tracks[self.index] = walker
        return tuple(tracks)


def cases(course):
    if course in DEVELOPMENT:
        first = DEVELOPMENT[course]
        for kind in ("pause", "reverse"):
            for profile in PROFILES:
                for seed in range(first, first + 15):
                    yield kind, profile, seed, "outlook"
    else:
        first = 831000 + 1000 * list(NEW).index(course)
        for i in range(36):
            # Independent seeds, balanced factorial design, rotating execution order.
            offset = i % len(MODES)
            for mode in MODES[offset:] + MODES[:offset]:
                yield KINDS[i % len(KINDS)], PROFILES[(i // len(KINDS)) % 2], first + i, mode


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(args):
    from avlite_coordination_demo.planning.recovery_diffusion import Refinement
    from avlite_coordination_demo.scenarios import recovery_carla as carla
    from avlite_coordination_demo.scenarios import recovery_study as api
    from avlite_coordination_demo.scenarios.recovery_traffic import Traffic

    root = Path(__file__).resolve().parents[1]
    weights = np.array(json.loads(args.model.read_text())["weights"])
    course = args.course
    path = args.output / course
    path.mkdir(parents=True, exist_ok=True)
    worker = (
        closing(ModelWorker(args.diffusion_python, args.diffusion_root.resolve()))
        if course in NEW
        else nullcontext(None)
    )
    if course in NEW:
        carla.COURSES[course] = NEW[course]
    with closing(carla.build(args.port, course, feedback=True)) as road, worker as model:
        sources = [
            p for name in ("planning", "scenarios") for p in (root / name).glob("recovery_*.py")
        ]
        sources.extend(
            root / "tools" / p
            for p in ("study_consequences.py", "study_crossing_changes.py", "recovery_worker.py")
        )
        sources.append(root / "planning/behavior_policy.py")
        settings = dict(
            course=road.metadata,
            goal=api.GOAL,
            deadline=api.HORIZON,
            dt=api.DT,
            observe_until=30,
            sources={str(p.relative_to(root)): sha(p) for p in sources},
            model=sha(args.model),
            diffusion=model.hashes if model else None,
            cases=list(cases(course)),
        )
        config = path / "protocol.json"
        encoded = json.dumps(settings, sort_keys=True, indent=2)
        if config.exists() and config.read_text() != encoded:
            raise ValueError("Changed protocol or code")
        config.write_text(encoded)
        for i, (kind, profile, seed, mode) in enumerate(cases(course), 1):
            dest = path / f"{kind}-{profile}-{seed}-{mode}.json"
            if dest.exists():
                continue
            trial = Crossing(api.Trial.generate("mixed", seed), kind, api.DT)
            traffic = Traffic(trial, profile)
            trace = []
            refiner = Refinement(model, "guided_refresh", seed) if mode == "guided" else None
            try:
                with closing(road(traffic)) as world:
                    result = api.drive(
                        traffic,
                        mode if mode in ("tree", "replan") else "interactive",
                        weights,
                        world,
                        trace=trace,
                        observe_until=30,
                        matched=True,
                        anticipate=mode in ("outlook", "guided"),
                        refiner=refiner,
                    )
            finally:
                if refiner:
                    refiner.stop("trial_end")
            row = dict(
                course=course,
                seed=seed,
                kind=kind,
                profile=profile,
                mode=mode,
                participants=world.participants,
                collisions=world.collisions,
                result=result,
                trace=trace,
                ego_inputs=traffic.inputs,
                refinements=refiner.events if refiner else [],
            )
            tmp = dest.with_suffix(".tmp")
            tmp.write_text(json.dumps(row, allow_nan=False, separators=(",", ":")))
            tmp.replace(dest)
            print(i, dest.stem, result["reason"], round(result["time"], 2), flush=True)


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    load_plugin()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--course", choices=[*DEVELOPMENT, *NEW], required=True)
    parser.add_argument("--port", type=int, default=2000)
    parser.add_argument("--model", type=Path, default=Path("models/recovery_choice/model.json"))
    parser.add_argument("--diffusion-python", type=Path)
    parser.add_argument("--diffusion-root", type=Path)
    args = parser.parse_args()
    if args.course in NEW and not (args.diffusion_python and args.diffusion_root):
        parser.error("The comparison needs both diffusion paths")
    run(args)
