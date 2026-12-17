"""Single-use, non-blocking preparation of one surveyed alternative."""

import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from threading import get_ident
from time import perf_counter_ns, thread_time_ns
from types import SimpleNamespace

import numpy as np
from shapely import wkb

from .route_stopping import cancellation_speed_limit


@dataclass(frozen=True)
class BranchInput:
    """All inputs to the static speed check. No executor or actor references."""

    points: bytes
    boundary: bytes
    width: float
    length: float
    speed: float
    clearance: float

    @classmethod
    def capture(cls, path, area, ego, speed, clearance):
        xy = np.asarray(path, dtype="<f8")
        if (
            xy.ndim != 2
            or xy.shape[1] != 2
            or len(xy) < 3
            or not np.isfinite(xy).all()
            or not all(math.isfinite(v) and v > 0 for v in (ego.width, ego.length, speed))
            or not math.isfinite(clearance)
            or clearance < 0
        ):
            raise ValueError("Invalid branch geometry or vehicle")
        return cls(xy.tobytes(), area.wkb, ego.width, ego.length, speed, clearance)

    def build(self, route_factory):
        path = np.frombuffer(self.points, dtype="<f8").reshape(-1, 2)
        vehicle = SimpleNamespace(width=self.width, length=self.length)
        limit = cancellation_speed_limit(
            path, vehicle, self.speed, self.clearance, wkb.loads(self.boundary)
        )
        if limit != self.speed:
            return None
        return route_factory(path, self.speed)


def _build(snapshot, route_factory):
    start = perf_counter_ns()
    cpu = thread_time_ns()
    plan = snapshot.build(route_factory)
    return plan, dict(
        started_ns=start,
        finished_ns=perf_counter_ns(),
        cpu_ns=thread_time_ns() - cpu,
        worker=get_ident(),
    )


class BranchJob:
    """One job per fork. Only the owner thread polls and accepts the result."""

    def __init__(self, route_factory, *, inline=False):
        self.factory = route_factory
        self.pool = (
            None
            if inline
            else ThreadPoolExecutor(max_workers=1, thread_name_prefix="avlite-branch")
        )
        self.snapshot = self.future = self.plan = None
        self.state = "idle"
        self.timing = {}

    def start(self, snapshot):
        if self.state != "idle":
            raise RuntimeError("Branch job already used")
        self.snapshot = snapshot
        self.state = "pending"
        self.timing.update(owner=get_ident(), submitted_ns=perf_counter_ns())
        try:
            if self.pool is None:
                self._receive(_build(snapshot, self.factory))
            else:
                self.future = self.pool.submit(_build, snapshot, self.factory)
        except Exception as exc:
            self._failed(exc)

    def _failed(self, exc):
        self.state = "failed"
        self.timing["error"] = type(exc).__name__

    def _receive(self, result):
        self.plan, timing = result
        self.timing.update(timing, observed_ns=perf_counter_ns())
        self.state = "ready" if self.plan is not None else "rejected"

    def poll(self):
        if self.state == "pending" and self.future.done():
            try:
                self._receive(self.future.result())
            except Exception as exc:
                self._failed(exc)
        return self.state

    def take(self, current):
        if self.poll() != "ready":
            return None
        plan, self.plan = self.plan, None
        if current != self.snapshot:
            self.state = "stale"
            return None
        self.state = "consumed"
        return plan

    def close(self):
        self.state = "closed"
        if self.pool is not None:
            self.pool.shutdown(wait=True, cancel_futures=True)
        self.plan = self.future = self.snapshot = None
