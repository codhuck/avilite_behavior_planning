"""Fit the time between a first pass proposal and physical return to lane."""

import argparse
import json
from collections import Counter
from math import ceil
from pathlib import Path

import numpy as np
from _bootstrap import load_plugin
from study_crossing_control import filename, schedule


def observed_return(raw, trial, start):
    from avlite_coordination_demo.planning.recovery_feasibility import CLEARANCE
    from avlite_coordination_demo.scenarios.recovery_study import DT

    away = False
    frames = raw.get("inputs", raw.get("ego_inputs"))
    for i in range(round(start / DT), len(frames)):
        x, y, _, vy = frames[i]
        t = i * DT
        away |= y < -3
        if away and abs(y) < 0.45 and abs(vy) < 0.6 and x >= trial.traffic(t)[0].x + CLEARANCE:
            return t - start
    return None


def proposal(raw, trial):
    """Rebuild the first decision from the recorded prefix only."""
    from avlite_coordination_demo.planning import recovery_choice as p
    from avlite_coordination_demo.scenarios.recovery_study import GOAL, HORIZON

    frames = raw.get("inputs", raw.get("ego_inputs"))
    previous = None
    exits = set()
    for i, q in enumerate(raw["trace"]):
        scene = p.Scene(
            q["t"],
            q["x"],
            q["y"],
            q["v"],
            frames[i * 8][3],
            trial.speed,
            tuple(p.Track(**t) for t in q["tracks"]),
        )
        exits = p.observed_exits(scene, previous, exits)
        if q["action"] == "pass":
            if abs(scene.y) >= 0.45:
                return None
            plan = p.OUTLOOK_SKILLS[1].solve(scene)
            forecast = p.evaluate_pass(
                scene,
                plan,
                p.intent(scene, previous),
                (GOAL, HORIZON),
                exits,
                reaction=p.REACTION_TIME,
                buffer=p.STOP_BUFFER,
                edge=p.CROSSING_EDGE,
            )
            if forecast is None:
                return None
            stored = q.get("pass_forecast")
            if stored is not None and vars(forecast) != stored:
                raise ValueError("Nominal proposal differs from the recorded one")
            return scene, plan, forecast
        previous = scene
    return None


def examples(root):
    from avlite_coordination_demo.planning.return_timing import features
    from avlite_coordination_demo.scenarios.recovery_study import Trial
    from study_consequences import DEVELOPMENT, NEW

    for course in sorted({**DEVELOPMENT, **NEW}):
        for _, kind, profile, seed in schedule(course):
            path = root / course / filename(kind, profile, seed, True)
            raw = json.loads(path.read_text())
            if (raw["course"], raw["seed"], raw["kind"], raw["profile"], raw["adaptive_entry"]) != (
                course,
                seed,
                kind,
                profile,
                True,
            ):
                raise ValueError(f"Unexpected trial {path}")
            trial = Trial.generate("mixed", seed)
            proposed = proposal(raw, trial)
            x = features(*proposed) if proposed else None
            if x is None:
                yield seed, None, None
                continue
            scene, _, forecast = proposed
            actual = observed_return(raw, trial, scene.stamp)
            if actual is None:
                raise ValueError(f"Unobserved training return {path}")
            yield seed, x, actual - forecast.return_s


def fit(rows):
    """Keep repeats of each initial condition on one side of the split."""
    from avlite_coordination_demo.planning.return_timing import FEATURES

    counts = Counter(seed for seed, x, _ in rows if x is not None)
    data = [(seed, x, error) for seed, x, error in rows if x is not None]
    X = np.array([x for _, x, _ in data])
    y = np.array([error for _, _, error in data])
    train = np.array([seed % 5 != 0 for seed, _, _ in data])
    frequency = np.array([1 / counts[seed] for seed, _, _ in data])
    # Huber loss limits the influence of interrupted returns. Regularize
    # slopes in standardized units, preserving the intercept.
    scale = X[train].std(axis=0)
    scale[0] = 1
    A = X[train] / scale
    w = np.zeros(X.shape[1])
    penalty = np.eye(len(w)) * 3
    penalty[0, 0] = 0
    for _ in range(32):
        residual = np.abs(y[train] - A @ w)
        W = frequency[train] / np.maximum(1.0, residual / 0.8)
        w = np.linalg.solve(A.T @ (W[:, None] * A) + penalty, A.T @ (W * y[train]))
    weights = w / scale
    errors = np.abs(y[~train] - X[~train] @ weights)
    radius = float(sorted(errors)[min(len(errors), ceil(0.9 * (len(errors) + 1))) - 1])
    return dict(
        features=FEATURES,
        weights=list(weights),
        radius=radius,
        constant_s=float(np.median(y[train])),
        total=len(rows),
        eligible=len(y),
        training=int(train.sum()),
        calibration=len(errors),
        unique_seeds=len(counts),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    load_plugin()
    model = fit(list(examples(args.archive)))
    args.output.write_text(json.dumps(model, indent=2, allow_nan=False) + "\n")
    print(model)
