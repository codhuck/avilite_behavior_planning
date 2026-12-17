"""AVLite task for stopped, validated urban route handovers.

Only the proposal worker sees a detached snapshot. All live stack access and
handover happen at the executor's before_replan boundary. The current approach
ends at a stop before the junction; failed planning never releases that stop.
"""

import math
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict

import numpy as np
from avlite.c40_execution.c43_task_strategy import TaskStrategy
from shapely.geometry import LineString, Point

from ..planning.urban_recourse import (
    RouteChoice,
    RouteProposal,
    UrbanSnapshot,
    fallback_choice,
    validate_proposal,
)


class UrbanRecourseTask(TaskStrategy, abstract=True):
    def __init__(self, coordinator, routes, selector, *, deadline, approach_end, map_token):
        self.coordinator, self.routes, self.selector = coordinator, dict(routes), selector
        self.deadline, self.approach_end, self.map_token = deadline, tuple(approach_end), map_token
        self.lines = {key: LineString(route.path) for key, route in self.routes.items()}
        self.generation = 0
        self.phase, self.selected = "APPROACH", None
        self.events = []
        self.future = self.pool = None
        self.worker_expired = False
        self.cancelled = threading.Event()
        self.next_try = 0.0
        self.submitted = 0.0
        self.context_map = None

    def execute(self, executer, event=None):
        pass  # Runs only after perception, through before_replan.

    def before_step(self, ex, *, tasks_enabled=True):
        if self.phase in {"CLOSED", "EXPIRED"}:
            ex.hold_motion(self, "recourse_requires_new_mission")
            return
        if not tasks_enabled and self.phase not in {"CLOSED", "EXPIRED"}:
            self.cancelled.set()
            ex.hold_motion(self, "recourse_tasks_disabled")
            self.phase = "EXPIRED"
            self.log(float(ex.elapsed_sim_time), "refused", reason="tasks_disabled")

    def prepare_reset(self, ex):
        self.close()
        self.generation += 1
        ex.hold_motion(self, "recourse_reset_requires_new_mission")

    def snapshot(self, ex):
        pm, now = ex.pm, float(ex.pm.simulation_time)
        observation = getattr(pm, "environment_observation", None)
        fresh = observation is not None and observation.status == "ok"
        stamp = observation.time if observation is not None else now
        ego = pm.ego_vehicle
        point = Point(ego.x, ego.y)
        choices = []
        for name, route in self.routes.items():
            line = self.lines[name]
            progress = line.project(point)
            length = max(0, line.length - progress)
            nearby = [
                a
                for a in pm.agent_vehicles
                if line.project(Point(a.x, a.y)) > progress + ego.length / 2
                and line.distance(Point(a.x, a.y)) < (ego.width + a.width) / 2 + 0.3
            ]
            blocked = any(abs(a.velocity) < 0.15 and a.length > 1 for a in nearby)
            clearance = min((point.distance(Point(a.x, a.y)) for a in nearby), default=30)
            heading = np.unwrap(
                np.arctan2(np.diff(np.array(route.path)[:, 1]), np.diff(np.array(route.path)[:, 0]))
            )
            turn_cost = float(np.abs(np.diff(heading)).sum())
            cruise = max(0.5, max(route.velocity))
            choices.append(
                RouteChoice(
                    name,
                    length,
                    length / cruise + turn_cost * 2 + 5,
                    blocked,
                    len(nearby),
                    clearance,
                    turn_cost,
                )
            )
        choices.append(RouteChoice("wait", 0, 2, False, wait=True))
        return UrbanSnapshot(
            self.generation,
            self.map_token,
            now,
            stamp,
            max(0, self.deadline - now),
            abs(ego.velocity),
            fresh,
            tuple(choices),
        )

    def log(self, now, action, **values):
        self.events.append(dict(time=now, action=action, generation=self.generation, **values))

    def before_replan(self, ex, sensors=None):
        if self.phase in {"EXPIRED", "CLOSED"}:
            return
        now, ego = float(ex.pm.simulation_time), ex.pm.ego_vehicle
        if self.context_map is None:
            self.context_map = ex.pm.map
        if ex.pm.map is not self.context_map:
            self.cancelled.set()
            ex.hold_motion(self, "mission_map_changed")
            self.phase = "EXPIRED"
            self.log(now, "refused", reason="map_changed")
            return
        if now >= self.deadline:
            ex.hold_motion(self, "mission_deadline")
            self.cancelled.set()
            self.phase = "EXPIRED"
            self.log(now, "expired")
            return
        if self.phase == "EXECUTING":
            return
        at_gate = math.dist((ego.x, ego.y), self.approach_end) < 1.5
        stopped = abs(ego.velocity) <= 0.1 and abs(ex.world.get_ego_state().velocity) <= 0.1
        if not at_gate or not stopped:
            return
        ex.hold_motion(self, "urban_recourse_pending")
        self.phase = "PLANNING"
        if self.future is not None:
            if self.worker_expired:
                if self.future.done():
                    self.future = None
                    self.worker_expired = False
                    self.log(now, "discarded", reason="worker_watchdog")
                return
            if not self.future.done():
                if time.perf_counter() - self.submitted <= self.selector.budget + 0.05:
                    return
                self.cancelled.set()
                self.worker_expired = True
                # A worker cannot block control. Use a newly checked rule proposal;
                # never install the late result or start a second concurrent job.
                current = self.snapshot(ex)
                choice = fallback_choice(current)
                proposal = RouteProposal(
                    self.generation,
                    self.map_token,
                    now,
                    choice.name if choice else None,
                    "rule_fallback",
                    0,
                    {"fallback_reason": "worker_watchdog"},
                )
            else:
                try:
                    proposal = self.future.result()
                except Exception as error:
                    current = self.snapshot(ex)
                    choice = fallback_choice(current)
                    proposal = RouteProposal(
                        self.generation,
                        self.map_token,
                        now,
                        choice.name if choice else None,
                        "rule_fallback",
                        0,
                        {"fallback_reason": type(error).__name__},
                    )
                self.future = None
            self._apply(ex, proposal)
            return
        if now < self.next_try:
            return
        snapshot = self.snapshot(ex)
        if not snapshot.fresh or not 0 <= now - snapshot.observation_time <= 0.3:
            self.next_try = now + 0.2
            return
        self.generation += 1
        snapshot = self.snapshot(ex)
        self.cancelled = threading.Event()
        if self.pool is None:
            self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="urban-proposal")
        self.submitted = time.perf_counter()
        self.future = self.pool.submit(self.selector.choose, snapshot, self.cancelled.is_set)
        self.log(now, "submitted", snapshot=asdict(snapshot))

    def _apply(self, ex, proposal):
        current = self.snapshot(ex)
        reason = validate_proposal(proposal, current)
        self.log(current.time, "proposal", proposal=asdict(proposal), rejection=reason)
        self.next_try = current.time + 0.5
        if reason:
            return
        if proposal.option == "wait":
            self.phase = "WAITING"
            self.next_try = current.time + 2
            return
        previous = ex.local_planner
        self.coordinator.request(ex, "road-rules", self.routes[proposal.option])
        result = self.coordinator.last_result or {}
        if result.get("status") != "selected" or ex.local_planner is previous:
            self.log(
                current.time,
                "handover_rejected",
                reason=result.get("reason", "handover_not_committed"),
            )
            return
        self.selected, self.phase = proposal.option, "EXECUTING"
        self.log(
            current.time,
            "installed",
            option=self.selected,
            source=proposal.source,
            strategy=self.coordinator.last_result,
        )
        ex.release_motion(self)

    def close(self):
        self.cancelled.set()
        if self.pool is not None:
            self.pool.shutdown(wait=True, cancel_futures=True)
        self.phase = "CLOSED"
