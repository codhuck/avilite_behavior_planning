"""Synthetic campus fixtures for the AVLite passenger planner, all units SI."""

import math
from dataclasses import replace

import numpy as np
from avlite.c10_perception.c11_perception_model import EgoState, PerceptionModel
from avlite.c20_planning.c21_planning_model import GlobalPlan
from avlite.c40_execution.c49_settings import ExecutionSettingsSchema
from avlite.c50_common.c54_trajectory_tracker import TrajectoryTracker
from shapely.geometry import box

from ..execution.passenger import PassengerPlanner
from ..execution.runtime import PlanningBasicSim, PlanningSyncExecuter
from ..missions.passenger import Journal, Trip
from ..parking.planner import ParkingController, footprint
from ..planning.passenger_routes import Bay, Campus, Scene
from ..planning.passenger_routes import NearStop as NearStop
from ..planning.surveyed_route import SurveyedRoutePlanner
from .mission_physics import shuttle_settings


def campus(mode="perpendicular_forward", shift=0):
    stage = 68 + shift
    bays = {}
    for side, name in [(1, "north"), (-1, "south")]:
        if mode == "parallel":
            x, y = stage - 9, side * 3
            goal = (x, y, 0.0)
            bay = box(x - 3.8, y - 1.5, x + 3.8, y + 1.5)
        else:
            sign = 1 if mode == "perpendicular_forward" else -1
            x, y = stage + 12 * sign, 11 * side
            goal = (x, y, sign * side * math.pi / 2)
            bay = box(x - 1.6, y - 3, x + 1.6, y + 3)
        bays[name] = Bay(side, bay, goal, mode)
    return Campus(
        f"campus-{mode}-{shift}",
        22 + shift,
        {
            "main": ("главн", "перв"),
            "east": ("втор", "боков", "восточ"),
            "central": ("трет", "центральн"),
        },
        {"main": (43 + shift, 5), "east": (45 + shift, -5), "central": (46 + shift, 0)},
        stage,
        box(-6, -17, stage + 22, 17),
        bays,
    )


class Ride:
    def __init__(self, site, parking_only=False, **kwargs):
        start = site.stage if parking_only else 0.0
        ego = EgoState(x=start, y=0.0, theta=0.0)
        pm = PerceptionModel(ego_vehicle=EgoState(x=start, y=0.0, theta=0.0))
        points = [(x, 0.0) for x in np.linspace(-4, site.stage + 20, 600)]
        route = GlobalPlan(
            path=points,
            velocity=[1.0] * len(points),
            start_point=points[0],
            goal_point=points[-1],
            trajectory=TrajectoryTracker(path=points, velocity=[1.0] * len(points)),
        )
        controller = ParkingController()
        world = PlanningBasicSim(
            ego,
            pm=PerceptionModel(ego_vehicle=ego),
            controller=controller,
            setting=ExecutionSettingsSchema(c46_npc_control=False),
        )
        self.plan = PassengerPlanner(route, pm, site, **kwargs)
        self.ex = PlanningSyncExecuter(
            pm,
            world=world,
            controller=controller,
            global_planner=SurveyedRoutePlanner(route=route),
            local_planner=self.plan,
            tasks=[],
        )
        self.trace = []
        self.contacts = self.outside = 0

    def tick(self, scene):
        p = self.plan
        p.scene = scene
        self.ex.step(
            sim_dt=0.05,
            control_dt=0.05,
            replan_dt=0.05,
            perception_dt=0.05,
            pace_control=False,
            pace_replan=False,
        )
        e = self.ex.world.get_ego_state()
        body = footprint((e.x, e.y, e.theta), e.length, e.width)
        self.contacts += int(any(body.intersects(o) for o in scene.obstacles))
        self.outside += int(not p.site.area.covers(body))
        self.trace.append(
            (
                round(self.ex.elapsed_sim_time, 4),
                float(e.x),
                float(e.y),
                float(e.theta),
                float(e.velocity),
                p.state,
                p.last_revision,
            )
        )
        p.now = self.ex.elapsed_sim_time

    def close(self):
        self.plan.close()
        self.ex.stop()


def run(
    *,
    parking=None,
    change=None,
    blocked_return=False,
    delay=2.0,
    mode="preserve",
    block=True,
    reopen=None,
    reply="второй вход",
    shift=0,
    command=None,
    background=True,
    reuse=True,
    occupied=(),
    crossing=False,
    late_block=False,
    test_map=False,
    after_turn=False,
    traffic=False,
    outage=False,
    restricted=False,
    live=None,
    site=None,
):
    site = site or campus(parking or "perpendicular_forward", shift)
    if test_map:
        site = replace(
            site,
            name="annex",
            fork=16,
            stops={"main": (40.0, 6.0), "east": (42.0, -6.0), "central": (48.0, 0.25)},
        )
    colors = {"north": "white", "south": "black"}
    with shuttle_settings():
        ride = Ride(site, parking_only=bool(parking), mode=mode, background=background, reuse=reuse)
        p = ride.plan
        try:
            p.scene = Scene(0.0, colors=colors)
            if isinstance(command, Trip):
                p.start(command)
            else:
                p.submit(
                    command
                    or (
                        "Припаркуйся возле белого автомобиля"
                        if parking
                        else "Высади меня у главного входа к 09:02, потом припаркуйся"
                    ),
                    message_id="initial",
                )
            asked = changed = turn = None
            if p.worker.job:
                p.worker.job.result(timeout=5)
            original_offer = None
            response = False
            for i in range(2800):
                t = ride.ex.elapsed_sim_time
                obstacles = [site.bays[k].shape for k in occupied]
                if block and not parking and t >= 4 and (reopen is None or t < reopen):
                    x, y = site.stops["main"]
                    obstacles.append(box(x - 2, y - 1, x + 2, y + 1))
                if late_block and t >= 6:
                    x, y = site.stops["east"]
                    obstacles.append(box(x - 2, y - 1, x + 2, y + 1))
                if p.offer and asked is None:
                    asked = p.offer["expires"] - p.window
                    original_offer = p.offer["id"]
                if (
                    not live
                    and not response
                    and asked is not None
                    and delay is not None
                    and t + 1e-8 >= asked + delay
                ):
                    p.submit(reply, message_id="reply", version=1, offer_id=original_offer)
                    response = True
                if (
                    not live
                    and changed is None
                    and change is not None
                    and p.state == "PARKING"
                    and p.progress() >= change
                ):
                    changed = p.progress()
                    p.submit(
                        "Стой, лучше припаркуйся на противоположной стороне.",
                        message_id="change",
                        version=p.trip.version,
                    )
                if changed is not None and blocked_return:
                    offset = -2.0 if parking == "perpendicular_forward" else 2.0
                    x = site.stage + offset
                    obstacles.append(box(x - 0.15, -0.2, x + 0.15, 0.2))
                e = ride.ex.world.get_ego_state()
                if after_turn and p.state == "TO_DROP" and e.x >= site.fork + 4:
                    if turn is None:
                        turn = t
                    if t - turn < 7:
                        x, y = site.stops[p.target]
                        obstacles.append(box(x - 7, y - 1.5, x - 4, y + 1.5))
                if traffic:
                    for j in range(6):
                        x = 85 - 3 * t + 9 * j
                        if -6 < x < site.stage + 22:
                            obstacles.append(box(x - 2, -15, x + 2, -13))
                crossing_now = crossing and 1 <= t < 6
                if crossing_now:
                    y = 5 - 2 * (t - 1)
                    obstacles.append(box(12.7, y - 0.3, 13.3, y + 0.3))
                scene = Scene(
                    t - 1 if outage and 2 < t < 4 else t,
                    tuple(obstacles),
                    colors=colors,
                    pedestrian_m=max(0, 13 - e.x) if crossing_now else None,
                    following=traffic,
                    visible_m=4 if restricted and t < 2 else None,
                    passing_forbidden=crossing,
                )
                if live:
                    p.scene = scene
                    live(p, scene)
                if t >= 1 and t < 1.05 and crossing:
                    scene = replace(scene, visible_m=4)
                ride.tick(scene)
                if (
                    p.state in ("COMPLETE", "CANCELLED", "ASSISTANCE")
                    or (not live and p.state == "IDLE")
                ) and abs(ride.trace[-1][4]) < 0.02:
                    break
            assert Journal.replay(p.log.events) == p.trip
            return dict(
                state=p.state,
                entrance=p.target,
                bay=p.selected,
                drop_time=p.drop_time,
                changed=changed,
                contacts=ride.contacts,
                outside=ride.outside,
                events=p.log.events,
                trace=ride.trace,
            )
        finally:
            ride.close()
