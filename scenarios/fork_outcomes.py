"""Causal fork observer shared by online trials and logged replay."""

import math
from dataclasses import asdict

from shapely.geometry import Point

from ..execution.behavior_task import RuleBehaviorTask
from ..execution.mission_runtime import hold_motion
from ..planning.fork_outcomes import LANDMARKS, candidates
from .traffic_fork import ForkSkills, ForkTrial


def options(sim, row):
    point = Point(row["x"], row["y"])
    return candidates(
        row["tracks"],
        sim.spec.side,
        row["streak"] >= 6,
        row["matches"] >= 6,
        sim.line.length - sim.line.project(point),
        sim.profile.duration(sim.branch_line.project(point)),
        sim.spec.preparation,
    )


class ForkObserver:
    """One forecast per action at request time and one per terminal distance gate."""

    def __init__(self, model):
        self.model = model
        self.requested = False
        self.seen = set()

    def observe(self, sim, row):
        result = {}
        if not self.requested and row["proposal"] is not None:
            self.requested = True
            result["actions"] = {}
            for road, option in options(sim, row).items():
                forecast = self.model.predict(option, row["time"], sim.spec.deadline)
                result["actions"][road] = asdict(forecast) if forecast else None
        distance = math.dist((row["x"], row["y"]), sim.nominal[-1])
        for gate in LANDMARKS:
            if gate in self.seen or distance > gate:
                continue
            self.seen.add(gate)
            speed = abs(row["speed"])
            estimate = self.model.terminal(gate, distance, speed) if speed <= 3 else None
            result.setdefault("terminal", []).append(
                dict(
                    landmark=gate,
                    distance=distance,
                    speed=speed,
                    forecast=asdict(estimate) if estimate else None,
                )
            )
        return result


class SettledForkSkills(ForkSkills):
    """Keep braking through the delayed actuator response on the last waypoint."""

    _rest_since = None
    _stop_request = None

    def before_step(self, ex, request):
        super().before_step(ex, request)
        if self.active not in self.routes:
            return
        # The latest world pose can enter the braking zone one tick before
        # the perception sample. Both still have to agree to finish.
        ego = ex.world.get_ego_state()
        line = self._active_line
        point = Point(ego.x, ego.y)
        radius = 0.8 if RuleBehaviorTask.stopped(ex) else 0.68
        if (
            line.length - line.project(point) <= radius
            and point.distance(Point(self._active_route.path[-1])) <= radius
        ):
            self.arrival = True
            hold_motion(ex, self, "route_arrival")

    def poll(self, ex, request):
        if self.active in self.routes:
            self._check_owner(ex)
            if request.request_id != self.request_id:
                raise ValueError("Wrong active skill request")
            if self._stop_request != self.request_id:
                self._stop_request = self.request_id
                self._rest_since = None
            if not self.arrival or not RuleBehaviorTask.stopped(ex):
                self._rest_since = None
                return None
            now = float(ex.elapsed_sim_time)
            if self._rest_since is None:
                self._rest_since = now
            if now - self._rest_since < 0.10 - 1e-6:
                return None
        return super().poll(ex, request)

    def cancel(self, ex, request):
        super().cancel(ex, request)
        self._rest_since = self._stop_request = None
        self.arrival = False


class ForecastTrial(ForkTrial):
    """Log forecasts without feeding predictions back to the control policy."""

    skill_type = SettledForkSkills

    def __init__(self, case, model):
        super().__init__(case)
        self.observer = ForkObserver(model)

    def tick(self, **kwargs):
        row = super().tick(**kwargs)
        event = self.observer.observe(self, row)
        if event:
            row["forecast"] = event
        return row
