"""Evaluate admission to an overtake against the unchanged controller."""

import argparse
import json
from collections import Counter
from contextlib import closing, nullcontext
from dataclasses import replace
from pathlib import Path

import numpy as np
from _bootstrap import load_plugin
from analyze_courses import export
from study_consequences import KINDS, NEW, PROFILES, Crossing, sha
from study_crossing_control import BASE, MODEL

COURSES = {"town04-22": 881000, "town04-23": 882000, "basic": 873000}
MODES = ("observe", "defer", "staged")


class Approach(Crossing):
    """Keep pedestrian timing fixed while changing the crossing station."""

    def __init__(self, trial, kind, dt, layout):
        super().__init__(trial, kind, dt)
        # Scene construction only. Keep the scripted lead clear of the walker.
        self.station = self.original.x if layout == "standard" else trial.traffic(20)[0].x + 7

    def traffic(self, t):
        tracks = list(super().traffic(t))
        tracks[self.index] = replace(tracks[self.index], x=self.station)
        return tuple(tracks)


def schedule(course):
    for i in range(24):
        for layout in ("standard", "near"):
            yield dict(
                seed=COURSES[course] + i,
                kind=KINDS[i % len(KINDS)],
                profile=PROFILES[(i // len(KINDS)) % len(PROFILES)],
                layout=layout,
            )


def scenario(case):
    from avlite_coordination_demo.scenarios.recovery_study import DT, Trial

    return Approach(Trial.generate("mixed", case["seed"]), case["kind"], DT, case["layout"])


def run(road, case, mode, weights, *, return_estimator=None):
    from avlite_coordination_demo.scenarios.recovery_study import drive
    from avlite_coordination_demo.scenarios.recovery_traffic import Traffic

    traffic = Traffic(scenario(case), case["profile"])
    trace = []
    with closing(road(traffic)) as world:
        result = drive(
            traffic,
            "interactive",
            weights,
            world,
            trace=trace,
            observe_until=30,
            matched=True,
            anticipate=True,
            adaptive_entry=True,
            pass_check=mode,
            return_estimator=return_estimator,
        )
        last = world.observe(result["time"], traffic)
        terminal = (last.x, last.y, last.v, last.vy)
    return dict(
        case=case,
        mode=mode,
        result=result,
        trace=trace,
        inputs=traffic.inputs,
        terminal=terminal,
        participants=getattr(world, "participants", None),
        collisions=getattr(world, "collisions", []),
    )


def measure(raw):
    """Replay the inputs independently of the forecast. Score the first proposal only."""
    from avlite_coordination_demo.planning.recovery_choice import (
        FRONT_CLEARANCE,
        REACTION_TIME,
        STOP_BUFFER,
    )
    from avlite_coordination_demo.planning.recovery_feasibility import BRAKE, CLEARANCE
    from avlite_coordination_demo.scenarios.recovery_study import DT, GOAL, HORIZON, Scene
    from avlite_coordination_demo.scenarios.recovery_traffic import Traffic

    case, mode, result, trace = (raw[k] for k in ("case", "mode", "result", "trace"))
    walk = scenario(case)
    traffic = Traffic(walk, case["profile"])
    frames = raw["inputs"]
    if len(frames) != round(result["time"] / DT) or len(trace) != (len(frames) + 7) // 8:
        raise ValueError("Incomplete trial")
    part = raw["participants"]
    if part is not None:
        ids = [part["sensor"], part["ego"], *part["tracks"].values()]
        if (
            set(part["tracks"]) != {o.key for o in traffic.current}
            or len(ids) != len(set(ids))
            or min(ids) <= 0
            or part["frame"] <= 0
            or bool(raw["collisions"]) != bool(result["sensor"])
            or any(c["ego"] != part["ego"] for c in raw["collisions"])
        ):
            raise ValueError("Invalid actor log")
    for i, frame in enumerate(frames):
        scene = Scene(i * DT, *frame, walk.speed, traffic.current)
        if i % 8 == 0:
            q = trace[i // 8]
            if (q["t"], q["x"], q["y"], q["v"]) != (scene.stamp, *frame[:3]) or q["tracks"] != [
                vars(o) for o in traffic.current
            ]:
                raise ValueError("Inconsistent decision inputs")
        traffic.advance(scene)
    if any(result[k] != v for k, v in traffic.metrics().items()):
        raise ValueError("Driver replay differs")
    clear = next(
        i * DT
        for i in range(round(walk.start / DT), round(30 / DT))
        if not -5.15 < walk.traffic(i * DT)[walk.index].y < 1.65
    )
    proposals = [q for q in trace if "pass_forecast" in q]
    first = proposals[0] if proposals else {}
    forecast = first.get("pass_forecast", {})
    deferred = sum(q["pass_forecast"]["deferred"] for q in proposals)
    entry = returned = reserve = None
    away = False
    for i, (x, y, v, vy) in enumerate([*frames, raw["terminal"]]):
        t = i * DT
        if entry is None and x >= walk.station - FRONT_CLEARANCE:
            entry = t
        if t < first.get("t", float("inf")) or returned is not None:
            continue
        away |= y < -3.0
        if away and abs(y) < 0.45 and abs(vy) < 0.6 and x >= walk.traffic(t)[0].x + CLEARANCE:
            returned = t
            if t < clear:
                reserve = walk.station - x - STOP_BUFFER - REACTION_TIME * v - v * v / (2 * BRAKE)
            in_time = t <= HORIZON and x <= GOAL
    # A return after the pedestrian has cleared does not demonstrate
    # that the car could have stopped before an occupied crossing.
    protected = returned is not None and in_time and reserve is not None and reserve >= 0
    return dict(
        **case,
        mode=mode,
        reason=result["reason"],
        time=result["time"],
        sensor=result["sensor"],
        gap=result["min_gap"],
        background_gap=result["background_gap"],
        station=walk.station,
        clear=clear,
        entry=entry,
        interval=round(entry - clear, 5) if entry is not None else None,
        proposed=first.get("t"),
        forecast=forecast.get("reason"),
        eta=forecast.get("return_s"),
        deferred=deferred,
        staged=sum(q["reason"] == "staged_pass" for q in proposals),
        returned=returned,
        reserve=reserve,
        protected=protected,
        predicted_reserve=forecast.get("stop_margin_m"),
        p95_ms=result["p95_ms"],
    )


def study(root, course, port):
    from avlite_coordination_demo.scenarios import recovery_study as api

    if course == "basic":
        factory = nullcontext(api.BasicRoad)
    else:
        from avlite_coordination_demo.scenarios import recovery_carla as sim

        sim.COURSES.update(NEW)
        factory = closing(sim.build(port, course, feedback=True))
    weights = np.array(json.loads(MODEL.read_text())["weights"])
    folder = root / course
    folder.mkdir(exist_ok=True, parents=True)
    rows = []
    with factory as road:
        paths = [
            MODEL,
            Path(__file__).resolve(),
            BASE / "planning/behavior_policy.py",
            BASE / "tools/study_consequences.py",
            BASE / "tools/study_crossing_changes.py",
        ]
        for sub in ("planning", "scenarios"):
            paths.extend((BASE / sub).glob("recovery_*.py"))
        protocol = dict(
            course=getattr(road, "metadata", course),
            cases=list(schedule(course)),
            modes=list(MODES),
            sources={str(p.relative_to(BASE)): sha(p) for p in paths},
        )
        record = folder / "protocol.json"
        if record.exists() and json.loads(record.read_text()) != protocol:
            raise ValueError("Changed experiment protocol")
        record.write_text(json.dumps(protocol, sort_keys=True, indent=2))
        for case in schedule(course):
            offset = case["seed"] % len(MODES)
            for mode in MODES[offset:] + MODES[:offset]:
                dest = folder / f"{case['seed']}-{case['layout']}-{mode}.json"
                if not dest.exists():
                    tmp = dest.with_suffix(".tmp")
                    tmp.write_text(json.dumps(run(road, case, mode, weights), allow_nan=False))
                    tmp.replace(dest)
                raw = json.loads(dest.read_text())
                if raw["case"] != case or raw["mode"] != mode:
                    raise ValueError("Wrong trial")
                rows.append(measure(raw))
            if len(rows) % 12 == 0:
                print(course, len(rows), Counter(r["reason"] for r in rows), flush=True)
    export(folder / "metrics.csv", rows)
    for mode in MODES:
        group = [r for r in rows if r["mode"] == mode]
        print(
            mode,
            Counter(r["reason"] for r in group),
            Counter(r["forecast"] for r in group),
            "held",
            sum(bool(r["deferred"]) for r in group),
            "protected",
            sum(r["protected"] for r in group),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("course", choices=COURSES, nargs="+")
    parser.add_argument("--port", type=int, default=2494)
    args = parser.parse_args()
    load_plugin()
    for course in args.course:
        study(args.output, course, args.port)
