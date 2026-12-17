"""Paired computation/motion experiments and descriptive statistical summaries.

Layouts are sampled before evaluation and shared by every method. Observations
are simulator geometry. These are parking-task tests, not a reproduction of a
published benchmark or a test of learned multi-skill sequence composition.
"""

import math
from collections import defaultdict
from dataclasses import asdict, dataclass

import numpy as np
from shapely.geometry import box

from ..execution.compute_task import ComputeParkingOption
from ..parking.planner import ParkingRequest, footprint
from ..planning.computation import HandoverOption

CASES = ("open", "occupied_near", "changed_obstacle", "delayed", "tight_deadline")
METHODS = (
    "early",
    "stop",
    "slow",
    "compute_only",
    "joint",
    "diffusion",
    "classifier",
    "diffusion_8",
    "diffusion_48",
)


@dataclass(frozen=True)
class ParkingTrial:
    layout_seed: int
    case: str
    entries: tuple[float, float]
    offsets: tuple[tuple[float, float], tuple[float, float]]
    deadline: float
    injected_delay: float
    obstacle_time: float | None

    @classmethod
    def generate(cls, seed, case):
        if case not in CASES or not isinstance(seed, int) or seed < 0:
            raise ValueError("Unknown case or invalid layout seed")
        rng = np.random.default_rng(seed)
        first = float(rng.uniform(4.5, 6.5))
        entries = (first, first + float(rng.uniform(7.0, 9.0)))
        offsets = tuple(
            (float(rng.uniform(11.5, 12.5)), float(rng.uniform(10.5, 11.5))) for _ in entries
        )
        return cls(
            seed,
            case,
            entries,
            offsets,
            85.0 if case == "tight_deadline" else 120.0,
            4.0 if case in {"delayed", "changed_obstacle"} else 0.0,
            0.0 if case == "occupied_near" else 1.0 if case == "changed_obstacle" else None,
        )

    def options(self):
        options = []
        for i, (entry, (dx, dy)) in enumerate(zip(self.entries, self.offsets)):
            goal = (entry + dx, dy, math.pi / 2)
            request = ParkingRequest(
                goal, box(goal[0] - 1.8, dy - 3, goal[0] + 1.8, dy + 3), box(-5, -4, 45, 18)
            )
            options.append(
                ComputeParkingOption(
                    HandoverOption(f"bay_{i}", entry, math.hypot(dx, dy) * 1.25 / 0.4 + 6),
                    (entry, 0.0, 0.0),
                    request,
                )
            )
        return tuple(options)

    def obstacle_schedule(self):
        if self.obstacle_time is None:
            return ()
        return ((self.obstacle_time, (self.options()[0].request.goal,)),)

    def observations(self, now):
        return [
            footprint(pose, 4.5, 1.8, 0.0)
            for t, poses in self.obstacle_schedule()
            if now >= t
            for pose in poses
        ]

    def specification(self):
        return asdict(self)


def episode_metrics(report, deadline, expected_source):
    """Count failures and fallback episodes instead of filtering them out."""
    events = report["events"]
    selections = [e for e in events if e["event"] == "selection"]
    dispatches = [e for e in events if e["event"] == "dispatch"]
    sources = [e.get("selector", {}).get("source") for e in selections]
    fallback = sum(s == "rule_fallback" for s in sources)
    collisions = bool(report["collisions"] or report["physics_contacts"])
    boundary = bool(report["boundary_violations"])
    complete = report["state"] == "COMPLETE" and report["simulated_seconds"] <= deadline + 1e-6
    valid_model = expected_source not in {"diffusion", "classifier"} or (
        bool(dispatches)
        and all(e.get("selector", {}).get("source") == expected_source for e in dispatches)
        and fallback == 0
    )
    return dict(
        success=complete and not collisions and not boundary,
        collision=collisions,
        boundary_violation=boundary,
        fallback_selections=fallback,
        neural_dispatch_verified=valid_model,
        dispatches=len(dispatches),
        ready_results=sum(
            e["event"] == "worker_finished" and e["status"] == "ready" for e in events
        ),
        rejected_handovers=sum(e["event"] == "handover_rejected" for e in events),
        goal_rejections=sum(e["event"] == "goal_rejected" for e in events),
        selection_seconds=[e["scheduler_seconds"] for e in selections],
        snapshot_ages=[e["snapshot_age"] for e in events if "snapshot_age" in e],
        simulated_seconds=report["simulated_seconds"],
        wall_seconds=report["wall_seconds"],
        deadline_utilization=report["simulated_seconds"] / deadline,
        stopped_while_computing=report["stopped_while_computing"],
        compute_distance=report["compute_distance"],
    )


def wilson(successes, total):
    if total <= 0 or not 0 <= successes <= total:
        raise ValueError("Expected binomial counts")
    z = 1.959963984540054
    p, d = successes / total, 1 + z * z / total
    center = (p + z * z / (2 * total)) / d
    radius = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total**2)) / d
    return [max(0.0, center - radius), min(1.0, center + radius)]


def summarize(rows, reference="classifier"):
    """Pair by layout/case/policy seed; bootstrap layouts, not simulator ticks.

    Wilson intervals are descriptive: repeated conditions share a layout.
    Paired intervals use a layout cluster bootstrap and are suppressed below
    five independent layouts. This deliberately avoids certainty from 2 seeds.
    """
    identities = [(r["layout_seed"], r["case"], r["policy_seed"], r["method"]) for r in rows]
    if len(identities) != len(set(identities)):
        raise ValueError("Repeated evaluation episode")
    if len({r.get("simulator") for r in rows}) > 1:
        raise ValueError("Do not pool different simulators")
    groups = defaultdict(list)
    for row in rows:
        groups[row["method"]].append(row)
    result = {"methods": {}, "paired_against": reference, "paired": {}}
    for method, items in groups.items():
        metrics = [r["metrics"] for r in items]
        latency = [x for m in metrics for x in m["selection_seconds"]]
        successes = sum(m["success"] for m in metrics)
        result["methods"][method] = dict(
            episodes=len(items),
            success_count=successes,
            success_rate=successes / len(items),
            descriptive_wilson_95=wilson(successes, len(items)),
            independent_layouts=len({r["layout_seed"] for r in items}),
            collision_episodes=sum(m["collision"] for m in metrics),
            boundary_episodes=sum(m["boundary_violation"] for m in metrics),
            fallback_selections=sum(m["fallback_selections"] for m in metrics),
            unverified_neural_episodes=sum(not m["neural_dispatch_verified"] for m in metrics),
            rejected_handovers=sum(m["rejected_handovers"] for m in metrics),
            mean_dispatches=float(np.mean([m["dispatches"] for m in metrics])),
            mean_stopped_compute_seconds=float(
                np.mean([m["stopped_while_computing"] for m in metrics])
            ),
            successful_mission_seconds=[m["simulated_seconds"] for m in metrics if m["success"]],
            selection_ms_p50_p95_max=(np.quantile(latency, [0.5, 0.95, 1]) * 1000).tolist()
            if latency
            else [],
        )

    def key(row):
        return row["layout_seed"], row["case"], row["policy_seed"]

    reference_rows = {key(r): r for r in groups.get(reference, [])}
    for method, items in groups.items():
        if method == reference:
            continue
        clusters = defaultdict(list)
        paired_success_times = []
        count = 0
        for row in items:
            other = reference_rows.get(key(row))
            if other is None:
                continue
            a, b = row["metrics"], other["metrics"]
            clusters[row["layout_seed"]].append(int(a["success"]) - int(b["success"]))
            count += 1
            if a["success"] and b["success"]:
                paired_success_times.append(a["simulated_seconds"] - b["simulated_seconds"])
        if not count:
            continue
        values = list(clusters.values())
        interval = None
        if len(values) >= 5:
            rng = np.random.default_rng(20261205)
            means = []
            for indexes in rng.integers(len(values), size=(2000, len(values))):
                means.append(float(np.mean([v for i in indexes for v in values[i]])))
            interval = np.quantile(means, [0.025, 0.975]).tolist()
        result["paired"][method] = dict(
            pairs=count,
            layout_clusters=len(values),
            success_rate_difference=float(np.mean([v for c in values for v in c])),
            layout_bootstrap_95=interval,
            both_successful_pairs=len(paired_success_times),
            conditional_mean_time_difference=float(np.mean(paired_success_times))
            if paired_success_times
            else None,
        )
    return result
