"""Low-speed Town10 transfer of the frozen, stopped fork decision.

Only the runner knows the incident schedule. The decision receives a surveyed
two-lane corridor, ego odometry and the current road-frame LiDAR packet.
"""

from collections import deque
from dataclasses import asdict
from types import SimpleNamespace

import numpy as np
from shapely.geometry import box

from ..planning import merge_forecast as merge
from ..planning.branch_preparation import BranchInput, BranchJob
from ..planning.fork_selector import view
from ..planning.traffic_fork import TravelProfile, choose_road
from .city_stress import DT, WIDTH
from .rule_behavior import route_plan

GOAL = 72.0
DEADLINE = 32.0
REQUEST = 16


def survey(goal=GOAL):
    if not 66 <= goal <= 78:
        raise ValueError("Goal outside surveyed corridor")
    s = np.linspace(0, goal, round(4 * goal) + 1)
    u = np.clip(np.minimum(s, goal - s) / 23, 0, 1)
    d = WIDTH * u**3 * (10 - 15 * u + 6 * u**2)
    return np.column_stack((s, d))


def forecast_return(track, ranking, goal, station, budget):
    # Convert the legacy fork coordinate back to the observed road station.
    return merge.predict_return(
        ranking,
        rear=track["position"] + (goal - 21) - 22,
        speed=track["speed"],
        sigma=track["sigma"],
        gate=goal - 26,
        distance=goal - 26 - station,
        budget=budget,
        dt=DT,
    )


class TownChoice:
    cruise = 3.0

    def __init__(self, model, policy, prepare, *, goal=GOAL):
        if policy not in ("rules", "model", "merge", "probe") or prepare not in (
            "early",
            "request",
        ):
            raise ValueError("Unknown selection or preparation mode")
        self.model, self.policy, self.prepare = model, policy, prepare
        self.job = BranchJob(route_plan)
        self.goal = goal
        self.gate = goal - 26
        path = survey(goal)
        self.duration = TravelProfile(path).duration(0)
        self.snapshot = BranchInput.capture(
            path,
            box(-6, -1.75, goal + 6, 5.25),
            SimpleNamespace(length=4.0, width=2.0),
            self.cruise,
            0.2,
        )
        self.samples = deque(maxlen=12)
        self.clear = self.tick = self.dwell = self.merge_clear = 0
        self.merging = False
        self.path = self.road = None
        self.wait = 0
        self.events = []

    def observe(self, s, points):
        x, y = points.T
        rear = x[(x > s + 4) & (x < s + 30) & (abs(y) < 1.05)]
        blocked = ((x > s - 7) & (x < s + 28) & (abs(y - WIDTH) < 1.7)).any()
        self.clear = 0 if blocked else self.clear + 1
        if len(rear) < 6:
            self.samples.clear()
            return []
        self.samples.append(float(np.percentile(rear, 5)))
        if len(self.samples) < 6:
            return []
        times = np.arange(1 - len(self.samples), 1) * DT
        speed, rear_s = np.polyfit(times, self.samples, 1)
        sigma = np.std(self.samples - (speed * times + rear_s))
        # The original fork frame puts its last conflict at x=22, 21 m before goal.
        return [
            dict(
                lane=WIDTH,
                age=0,
                hits=len(times),
                sigma=float(sigma),
                speed=float(speed),
                position=float(rear_s - (self.goal - 21) + 22),
            )
        ]

    def select(self, tracks, s):
        state = self.job.poll()
        now = (self.tick - REQUEST) * DT
        args = (now, self.goal - s, self.duration, DEADLINE)
        valid = state in ("ready", "pending")
        rule = choose_road(tracks, 1, self.clear >= 6, valid, *args)
        scene = view(tracks, 1, self.clear, 6 if valid else 0, *args)
        ranking = self.model.select(scene, state)
        forecast = None
        target = rule.road
        if ranking is not None:
            if self.policy == "probe":
                # Measure actual bypass time even when all selectors would
                # stay behind the lead. The same admission and live checks apply.
                target = "branch"
            elif self.policy == "model":
                target = ranking.road
            elif self.policy == "merge":
                forecast = forecast_return(tracks[0], ranking, self.goal, s, scene.budget)
                target = forecast.road
        self.events.append(
            dict(
                tick=self.tick,
                state=state,
                tracks=tracks,
                clear=self.clear,
                rule=asdict(rule),
                scene=asdict(scene) if scene else None,
                model=asdict(ranking) if ranking else None,
                no_wait=self.model.rank(scene, wait_s=0).road if ranking else None,
                requested=target,
                forecast=asdict(forecast) if forecast else None,
            )
        )
        if target == "branch":
            if state == "pending":
                self.wait += 1
                return
            plan = self.job.take(self.snapshot)
            if plan is None:
                raise RuntimeError("Missing admitted route")
            self.path = np.asarray(plan.path)
        self.road = target

    def lateral(self, station):
        if self.path is None:
            return 0.0
        return float(np.interp(station, *self.path.T))

    def decide(self, frame, pose, packet):
        self.tick += 1
        s, d, _, speed = pose
        if self.tick == (1 if self.prepare == "early" else REQUEST):
            self.job.start(self.snapshot)
        self.job.poll()
        if (
            packet is None
            or packet[0] != frame
            or not len(packet[1])
            or not np.isfinite(packet[1]).all()
        ):
            self.clear = self.dwell = self.merge_clear = 0
            self.samples.clear()
            return dict(reason="missing_scan", road=self.road), 3.5, 0.0
        points = packet[1]
        if self.road is None:
            tracks = self.observe(s, points)
            if self.tick >= REQUEST and speed < 0.05:
                self.select(tracks, s)
        x, y = points.T
        lateral = np.interp(x, *self.path.T) if self.path is not None else 0.0
        ahead = x[(x > s) & (abs(y - lateral) < 1.45)]
        gap = float(min(ahead) - s) if len(ahead) else 100.0
        # A car beside the ego can be outside the pointwise path corridor.
        # Check the destination lane before committing to the return bend.
        merge_hold = False
        if self.road == "branch" and s >= self.gate - merge.APPROACH and not self.merging:
            occupied = ((x > s - merge.REAR) & (x < s + merge.FRONT) & (abs(y) < 1.65)).any()
            self.merge_clear = 0 if occupied else self.merge_clear + 1
            if s >= self.gate and self.merge_clear >= merge.CLEAR_SCANS:
                self.merging = True
            elif self.merge_clear < merge.CLEAR_SCANS:
                merge_hold = True
                gap = min(gap, self.gate + 5 - s)
        left = self.goal - s
        target = min(2.85, max(0.0, 0.7 * (gap - 5)), max(0.0, 0.75 * left))
        reason = "drive"
        if self.road is None:
            target, reason = 0.0, "observe" if self.tick < REQUEST else "wait"
        elif left <= 0.6:
            target, reason = 0.0, "goal"
        elif gap < 5.4:
            target, reason = 0.0, "merge_wait" if merge_hold else "yield"
        self.dwell = (
            self.dwell + 1
            if abs(left) < 1 and abs(d) < 0.5 and speed < 0.05 and reason == "goal"
            else 0
        )
        return dict(road=self.road, reason=reason, gap=gap, target=target), 3.5, target
