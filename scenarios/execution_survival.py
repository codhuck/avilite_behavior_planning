"""Extract landmarks without peeking beyond an observed vehicle-state prefix."""

import math

import numpy as np

from ..planning.execution_survival import landmark_features


def extract_landmarks(report, trial, *, interval=5.0):
    if interval <= 0 or not math.isfinite(interval):
        raise ValueError("Positive landmark interval required")
    handovers = [e for e in report["events"] if e["event"] == "handover"]
    if (
        len(handovers) != 1
        or report["reason"] not in {"parked", "mission_deadline"}
        or report.get("collisions")
        or report.get("boundary_violations")
        or report.get("physics_contacts")
    ):
        return []  # Competing failures are not silently relabeled as time censoring.
    handover = handovers[0]
    index = int(handover["option"].split("_")[-1])
    entry = (trial["entries"][index], 0.0, 0.0)
    offset = trial["offsets"][index]
    goal = (entry[0] + offset[0], offset[1], math.pi / 2)
    dispatch = next(
        e
        for e in reversed(report["events"])
        if e["event"] == "dispatch" and e["time"] <= handover["time"]
    )
    event = report["state"] == "COMPLETE"
    end = report["simulated_seconds"] if event else trial["deadline"]
    rows, past, next_stamp = [], [], handover["time"]
    for sample in report["trace"]:
        stamp = sample["time"]
        if stamp < handover["time"] - 1e-6:
            continue
        if stamp > end - 0.5:
            break
        past.append(sample)
        past = [p for p in past if p["time"] >= stamp - 3.0]
        if stamp + 1e-6 < next_stamp:
            continue
        traveled = sum(math.hypot(b["x"] - a["x"], b["y"] - a["y"]) for a, b in zip(past, past[1:]))
        recent = traveled / max(stamp - past[0]["time"], 1e-8)
        x = landmark_features(
            entry,
            goal,
            dispatch["effort"],
            (sample["x"], sample["y"], sample["yaw"]),
            max(0, stamp - handover["time"]),
            recent,
            sample["speed"],
        )
        rows.append(
            dict(
                features=x.tolist(),
                remaining=end - stamp,
                event=event,
                stamp=stamp,
                elapsed=max(0, stamp - handover["time"]),
            )
        )
        next_stamp = stamp + interval
    for row in rows:
        row["weight"] = 1 / len(rows)
    return rows


def survival_scores(model, rows, horizons=(10, 20, 40), *, rates=None):
    from scipy.special import log_ndtr

    if not rows:
        return dict(landmarks=0)
    x = np.array([r["features"] for r in rows])
    y = np.array([r["remaining"] for r in rows])
    events = np.array([r["event"] for r in rows])
    w = np.array([r["weight"] for r in rows])
    rates = np.ones(len(rows)) if rates is None else np.asarray(rates, float)
    if rates.shape != (len(rows),) or not np.isfinite(rates).all() or np.any(rates <= 0):
        raise ValueError("One finite positive execution rate per landmark required")
    mu = model.parameters(x) - np.log(rates)
    z = (np.log(y) - mu) / model.sigma
    nll = np.where(
        events, np.log(y * model.sigma) + 0.5 * z**2 + 0.5 * np.log(2 * np.pi), -log_ndtr(-z)
    )
    result = dict(
        landmarks=len(rows),
        event_landmarks=int(events.sum()),
        trajectory_weighted_nll=float(np.average(nll, weights=w)),
    )
    if events.any():
        result["uncensored_mae"] = float(
            np.average(abs((model.quantile(x) / rates)[events] - y[events]), weights=w[events])
        )
        result["uncensored_p90_coverage"] = float(
            np.average(y[events] <= (model.quantile(x, 0.9) / rates)[events], weights=w[events])
        )
    result["known_horizon_brier"] = {}
    for horizon in horizons:
        known = events | (y >= horizon)
        label = events & (y <= horizon)
        score = (model.cdf(x, horizon * rates) - label) ** 2
        result["known_horizon_brier"][str(horizon)] = dict(
            known=int(known.sum()),
            unknown=int((~known).sum()),
            score=float(np.average(score[known], weights=w[known])) if known.any() else None,
        )
    return result
