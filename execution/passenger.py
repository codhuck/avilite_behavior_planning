"""Opt-in passenger mission for surveyed pads. No hardware or ROS command transport."""

import math
import re
import time
from copy import copy
from types import SimpleNamespace

import numpy as np
from avlite.c20_planning.c21_planning_model import LocalPlan
from avlite.c20_planning.c23_local_planning_strategy import LocalPlanningStrategy

from ..missions.passenger import Interaction as I
from ..missions.passenger import Journal, Trip, parse
from ..parking.planner import ParkingPlanner
from ..planning.behavior_policy import (
    ActionAssessment,
    BehaviorAction,
    BehaviorContext,
    RuleBehaviorPolicy,
)
from ..planning.merge_gap import LAUNCH_S, ROLL_COMMAND, ROLL_DELAY, MergeGate, assess_merge
from ..planning.passenger_routes import Preparation, branches, check_road, distance, path, rollback


class PassengerPlanner(LocalPlanningStrategy, abstract=True):
    """AVLite local planner. All updates and replies run on the executor thread."""

    def __init__(
        self,
        route,
        pm,
        site,
        *,
        mode="preserve",
        reply_window=10.0,
        reuse=True,
        background=True,
        now_minutes=540,
    ):
        super().__init__(route, pm)
        if mode not in ("rules", "hold", "replan", "preserve") or not 0 < reply_window <= 120:
            raise ValueError("Invalid policy")
        self.route, self.site, self.mode = route, site, mode
        self.clock = now_minutes
        self.window = reply_window
        self.reuse = reuse
        self.background = background
        self.log = Journal(site.name)
        self.policy = RuleBehaviorPolicy()
        self.worker = Preparation(site)
        self.common = path((0.0, 0.0), (site.fork, 0.0))
        self.state = "IDLE"
        self.trip = self.scene = self.offer = self.parking = self.routes = None
        self.target = self.selected = self.drop_time = self.arrived = self.pending = None
        self.message_ids = set()
        self.serial = 0
        self._cache = {}
        self.previews = {}
        self._plan = LocalPlan()
        self.last_action = None
        self.last_revision = None
        self.last_lost = set()
        self.now = 0.0
        self.dropped = False
        self.rear_offset = 0.0
        self.reply = None
        self.question = None
        self.wait_since = None
        self.route_ms = 0.0
        self.exit_wait = False
        self.exit_declined = False
        self.near_declined = False
        self.near_committed = False
        self.previous_entrance = None
        self.pull_in_wait = None
        self.rejoin_since = None
        self.merge_gate = MergeGate()
        self.last_switch_station = site.fork

    @property
    def ego(self):
        return self.pm.ego_vehicle

    def emit(self, action, reason, **facts):
        return self.log.add(
            self.now,
            self.trip,
            action,
            reason,
            observed=self.scene.stamp if self.scene else None,
            **facts,
        )

    def note(self, action, reason, **facts):
        if self.last_action != (action, reason):
            self.emit(action, reason, **facts)
            self.last_action = (action, reason)

    def reject(self, reason):
        self.emit("REJECT", reason)
        return False

    def help(self, reason):
        self.state = "ASSISTANCE"
        self.reply = self.offer = None
        self.note(I.HELP, reason, message="Нужно вмешательство оператора. Причина — " + reason)

    def start(self, trip):
        if self.state != "IDLE" or (trip.entrance and trip.entrance not in self.site.stops):
            return self.reject("unknown_or_active")
        if trip.bay and trip.bay not in self.site.bays:
            return self.reject("unknown_space")
        self.trip = trip
        self.log.mission(self.now, trip)
        self.state = "APPROACH" if trip.entrance else "SELECT"
        self.target = trip.entrance
        if self.target and self.background:
            self.worker.submit(trip.version)
            self.emit(I.PREPARE, "surveyed_branches", targets=list(self.site.stops))
        return True

    def submit(self, text, *, message_id, offer_id=None, version=None, index=None):
        # A reply can arrive after the perception clock advances but before
        # the next planning step. Never backdate it to the previous step.
        if self.offer:
            self.now = max(self.now, float(self.pm.simulation_time))
        if message_id in self.message_ids:
            return self.reject("duplicate")
        self.message_ids.add(message_id)
        if self.question and not self.trip:
            original, prompt = self.question
            if "времени" in prompt and re.fullmatch(r"(?:к |до )?\d{1,2}:\d{2}", text.strip()):
                text = "к " + text.strip().split()[-1]
                text = re.sub(r"(?=,? (?:потом|затем|и припарку))|$", " " + text, original, count=1)
            elif "входа вас" in prompt and any(
                a in text.lower() for aliases in self.site.entrances.values() for a in aliases
            ):
                text = original + " " + text
            elif "место" in prompt and text.strip() in self.site.bays:
                return (
                    self.start(Trip(None, True, bay=text.strip()))
                    if "парку" in original.lower() and "высад" not in original.lower()
                    else self.reject("ambiguous_request")
                )

        cmd = parse(
            text,
            self.site.entrances,
            self.site.bays,
            now=self.now,
            clock_minutes=self.clock + self.now / 60,
            current=self.trip,
            colors=self.scene.colors if self.fresh() else None,
        )
        if cmd.kind == "why":
            return self.log.explain(self.now, self.trip, cmd.text, index)
        if cmd.kind == "stop" or (cmd.kind == "stop_change" and self.state != "PARKING"):
            self.offer = None
            self.pending = None
            self.state = "STOPPING"
            self.reply = None
            self.emit(I.ABORT, "explicit_stop", message="Вы попросили остановиться.")
            return True
        if self.trip and version != self.trip.version:
            if cmd.kind == "stop_change":
                self.pending = None
                self.state = "STOPPING"
            return self.reject("old_version")
        if cmd.kind == "rejoin":
            if (
                self.state != "TO_DROP"
                or not self.near_committed
                or self.dropped
                or not self.previous_entrance
                or self.previous_entrance not in self.routes
            ):
                return self.reject("no_active_pull_in")
            self.emit(
                I.ABORT,
                "passenger_changed_destination",
                message="Высадка отменена. Проверяю возврат в полосу.",
                destination=self.previous_entrance,
            )
            self.rejoin_since = float(self.pm.simulation_time)
            self.merge_gate = MergeGate()
            self.state = "REJOIN_WAIT"
            return True
        if cmd.kind == "change" and self.state == "RETURNING":
            target = cmd.trip.bay
            if (
                not self.fresh()
                or self.scene.available(self.site.bays[target].shape, target) != "free"
            ):
                return self.reject("replacement_unavailable")
            self.trip = cmd.trip
            self.log.mission(self.now, self.trip)
            self.emit("REUSE", "continue_return", target=target)
            return True
        if cmd.kind == "ask":
            self.question = (text, cmd.text)
            self.emit(I.ASK, "incomplete", message=cmd.text)
            return False
        if cmd.kind == "trip" and not self.trip:
            return self.start(cmd.trip)
        if cmd.kind in ("change", "stop_change", "trip") and self.state == "PARKING":
            if cmd.kind == "trip" and (not cmd.trip.bay or cmd.trip.entrance):
                self.emit(I.ASK, "missing_replacement", message="Уточните новое место парковки.")
                return False
            target = cmd.trip.bay
            if target == self.trip.bay and cmd.kind != "stop_change":
                self.emit("REUSE", "same_target", remaining=1 - self.progress())
                return True
            self.pending = self.trip.revise(bay=target)
            self.emit(
                I.ABORT,
                "new_goal",
                progress=self.progress(),
                target=target,
                message="Вы изменили место парковки.",
                total_m=sum(distance(ps) for _, ps in self.parking._segments),
            )
            self.state = "STOPPING"
            return True
        if cmd.kind not in ("yes", "no", "select", "wait") or not self.offer:
            return self.reject("no_offer")
        if offer_id != self.offer["id"] or self.now > self.offer["expires"] + 1e-8 or self.reply:
            return self.reject("obsolete_offer")
        selected = cmd.text if cmd.kind == "select" else self.offer["alternative"]
        if cmd.kind == "yes" and len(self.offer["options"]) > 1:
            self.emit(I.ASK, "ambiguous_reply", message="Какой вариант выбрать?")
            return False
        if selected not in self.offer["options"]:
            return self.reject("not_offered")
        self.emit(
            "REPLY",
            cmd.kind,
            offer_id=offer_id,
            received_at=self.now,
            expires=self.offer["expires"],
            target=self.trip.entrance if cmd.kind in ("no", "wait") else selected,
        )
        self.reply = self.trip.entrance if cmd.kind in ("no", "wait") else selected
        return True

    def fresh(self):
        return self.scene is not None and 0 <= self.now - self.scene.stamp <= 0.3

    def road_ok(self, poses):
        key = (
            id(poses),
            tuple(o for o in self.scene.obstacles if o.bounds[2] >= self.ego.x - self.ego.length),
        )
        if key not in self._cache:
            if len(self._cache) > 20:
                self._cache.clear()
            try:
                check_road(poses, self.site.area, self.ego, key[1])
                ok = True
            except ValueError:
                ok = False
            self._cache[key] = ok
        return self._cache[key]

    def bays(self):
        return sorted(
            (
                k
                for k, b in self.site.bays.items()
                if (not self.trip.bay or k == self.trip.bay)
                and (not self.trip.parking_type or b.mode == self.trip.parking_type)
                and self.scene.available(b.shape, k) == "free"
            ),
            key=lambda k: math.dist(self.site.bays[k].goal[:2], (self.ego.x, self.ego.y)),
        )

    def parking_forecast(self):
        # All surveyed exits meet at the same staging pose. Screen the full
        # manoeuvre here and solve again from the actual pose at handover.
        for key in self.bays():
            if key not in self.previews:
                ego = copy(self.ego)
                ego.x, ego.y, ego.theta, ego.velocity = self.site.stage, 0.0, 0.0, 0.0
                preview = ParkingPlanner(
                    self.route, SimpleNamespace(ego_vehicle=ego, simulation_time=self.now)
                )
                preview.rear_offset = self.rear_offset
                req = self.site.bays[key].request(self.site.area)
                preview.request_parking(req)
                preview.update_obstacles([], self.now)
                preview.replan()
                self.previews[key] = tuple(poses for _, poses in preview._segments)
            segments = self.previews[key]
            if segments and all(self.road_ok(poses) for poses in segments):
                return sum(distance(poses) for poses in segments) / 0.4 + 4
        return None

    def choices(self):
        options = {}
        if self.ego.x > self.site.fork + 0.1:
            return options
        parking_s = self.parking_forecast() if self.trip.park else 0
        if parking_s is None:
            return options
        for key, (drive, exit_path) in self.routes.items():
            if key in self.scene.unknown or not self.road_ok(drive):
                continue
            eta = (distance(drive) - self.ego.x) / 2 + 4
            if self.trip.drop_by is not None and self.now + eta > self.trip.drop_by:
                continue
            if self.trip.park:
                if not self.road_ok(exit_path):
                    continue
                if (
                    self.trip.park_by is not None
                    and self.now + eta + distance(exit_path) / 2 + 4 + parking_s > self.trip.park_by
                ):
                    continue
            options[key] = round(eta, 2)
        return options

    def commit(self, key):
        self.offer = None
        self.target = key
        self.arrived = None
        self.state = "TO_DROP"
        if key != self.trip.entrance:
            self.trip = self.trip.revise(entrance=key)
            self.log.mission(self.now, self.trip)
        self.emit("COMMIT", "checked_route", target=key, message="Выбран вход " + key)

    def review_near_stop(self):
        """An earlier drop-off changes the contract even with entrance substitution enabled."""
        active = self.offer and self.offer.get("near_stop")
        if not active and (
            self.offer or self.exit_declined or self.near_declined or self.mode == "rules"
        ):
            return False
        stop = self.scene.near_stop
        valid = (
            stop is not None
            and not self.trip.park
            and stop.key != self.target
            and stop.key in self.routes
            and stop.key not in self.scene.unknown
            and stop.key not in (self.scene.occupied_exits or ())
            and self.ego.x <= stop.last_switch
            and (self.trip.drop_by is None or self.now + stop.seconds <= self.trip.drop_by)
        )
        if active:
            offer, answer = self.offer, self.reply
            if answer == self.target:
                self.near_declined = True
                self.offer = self.reply = None
                return False
            expired = answer is None and self.now > offer["expires"] + 1e-8
            if not expired and (not valid or stop.key != offer["alternative"]):
                self.emit("WITHDRAW", "near_stop_unavailable", offer_id=offer["id"])
                self.offer = self.reply = None
                return False
            if answer is None and not expired:
                return True
            self.offer = self.reply = None
            if not expired and answer == stop.key:
                self.exit_wait = False
                self.previous_entrance = self.target
                self.near_committed = True
                self.commit(stop.key)
                return False
            self.near_declined = True
            if answer is None:
                self.emit("EXPIRED", "no_reply", offer_id=offer["id"])
                if self.trip.on_silence == "hold":
                    self.help("reply_timeout")
                    return True
            return False
        if not valid:
            return False
        expires = self.now + self.window
        if self.trip.drop_by is not None:
            expires = min(expires, self.trip.drop_by - stop.seconds)
        if expires <= self.now:
            return False
        self.serial += 1
        self.offer = dict(
            id=self.serial,
            alternative=stop.key,
            options={stop.key: stop.seconds},
            issued=self.now,
            expires=expires,
            diversion=True,
            near_stop=True,
        )
        why = (
            "Все доступные выезды заняты."
            if stop.reason == "all_exits_blocked"
            else "Из-за светофора можем опоздать."
        )
        self.emit(
            I.OFFER,
            stop.reason,
            **self.offer,
            message=why + " Высадить вас в кармане до перекрёстка? Дальше нужно идти пешком.",
        )
        return True

    def review_exit(self):
        """Reconsider an accepted stop while the paths still share an approach.

        Called only after the freshness and pedestrian checks. Keep the
        original contract until a live alternative is explicitly accepted.
        Return True to stop on the common section.
        """
        occupied = self.scene.occupied_exits
        if self.ego.x > self.last_switch_station:
            if self.offer:
                self.emit("WITHDRAW", "past_branch", offer_id=self.offer["id"])
                self.offer = self.reply = None
            self.exit_wait = self.exit_declined = False
            return False
        if occupied is None:
            return self.exit_wait
        if self.target in self.scene.blocked_exits and not self.exit_wait:
            self.exit_wait = True
            self.emit(
                "WAIT",
                "exit_blocked",
                target=self.target,
                message="Проезд занят. Жду перед перекрёстком.",
            )
        if not self.exit_wait:
            return False

        options = {
            k: v for k, v in self.choices().items() if k != self.target and k not in occupied
        }
        if self.reply is not None:
            selected = self.reply
            self.reply = self.offer = None
            if selected == self.target:
                self.exit_declined = True
            elif selected in options:
                self.exit_wait = self.exit_declined = False
                self.commit(selected)
                return False
            else:
                self.emit("REJECT", "unavailable_after_reply", target=selected)

        if self.target not in occupied:
            if self.offer:
                self.emit(
                    "WITHDRAW",
                    "exit_reopened",
                    offer_id=self.offer["id"],
                    message="Исходный проезд освободился.",
                )
                self.offer = None
            self.exit_wait = self.exit_declined = False
            self.emit(
                "RESUME",
                "exit_clear",
                target=self.target,
                message="Проезд освободился, продолжаю к выбранному входу.",
            )
            return False

        if self.offer and self.now > self.offer["expires"] + 1e-8:
            self.emit("EXPIRED", "no_reply", offer_id=self.offer["id"])
            self.offer = None
            self.exit_declined = True
            if self.trip.on_silence == "hold":
                self.help("reply_timeout")
                return True
        if self.offer and self.offer["options"].keys() - options.keys():
            self.emit(
                "WITHDRAW",
                "exit_unavailable",
                offer_id=self.offer["id"],
                message="Предложенный выезд больше не доступен.",
            )
            self.offer = None
        if not self.offer and options and not self.exit_declined and self.mode != "rules":
            best = min(options, key=options.get)
            if self.trip.alternative_allowed:
                self.exit_wait = False
                self.commit(best)
                return False
            self.serial += 1
            self.offer = dict(
                id=self.serial,
                alternative=best,
                options=options,
                expires=self.now + self.window,
                diversion=True,
            )
            self.emit(
                I.OFFER,
                "exit_blocked",
                **self.offer,
                message="Выезд занят. Подождать или изменить вход? "
                + ", ".join(f"{k} — прогноз {v} с" for k, v in options.items()),
            )
        return True

    def decide(self):
        ego = self.ego
        if self.routes is None:
            started = time.monotonic()
            if self.background:
                self.routes = self.worker.poll(self.trip.version)
            else:
                self.routes = branches(self.site)
            if self.routes is None:
                return self.drive(self.common)
            self.route_ms = (time.monotonic() - started) * 1000
            self.emit(
                "READY", "background" if self.background else "inline", fetch_ms=self.route_ms
            )
        started = time.monotonic()
        options = self.choices()
        check_s = time.monotonic() - started
        original = self.trip.entrance
        remaining = max(0.0, self.site.fork - ego.x)
        reserve = ego.velocity**2 / 3 + abs(ego.velocity) * 0.3 + 0.5
        free = max(0.0, remaining - reserve)
        # submit() checks the offer deadline at receipt. A yield or stale
        # observation may postpone execution, so recheck the route here.
        if self.reply is not None:
            key = self.reply
            self.reply = self.offer = None
            if key == original:
                self.state = "WAIT_ORIGINAL"
            elif key in options:
                self.commit(key)
            else:
                self.emit("REJECT", "unavailable_after_reply", target=key)
                if not options:
                    self.help("alternative_lost")
                    return self.hold()
        if self.state == "TO_DROP":
            return self.drive(self.routes[self.target][0])
        if self.offer:
            for lost in sorted(self.offer["options"].keys() - options.keys() - self.last_lost):
                self.emit(
                    "WITHDRAW",
                    "route_closed",
                    target=lost,
                    message="Вариант " + lost + " больше не проходит проверку.",
                )

                self.last_lost.add(lost)
        if original in options and (
            self.offer or self.state == "WAIT_ORIGINAL" or remaining <= 0.4
        ):
            self.commit(original)
            return self.drive(self.routes[original][0])
        if original not in options and not self.offer and self.state == "APPROACH":
            if self.trip.alternative_allowed and options:
                self.commit(min(options, key=options.get))
                return self.drive(self.routes[self.target][0])
            if not options:
                self.help("no_feasible_route")
                return self.hold()
            if self.mode == "rules":
                self.state = "WAIT_ORIGINAL"
            else:
                self.serial += 1
                self.last_lost.clear()
                self.offer = dict(
                    id=self.serial,
                    alternative=min(options, key=options.get),
                    expires=self.now + self.window,
                    options=options,
                )
                self.emit(
                    I.OFFER,
                    "original_unavailable",
                    **self.offer,
                    message="Исходный вариант недоступен. Подождать или выбрать другой вход? "
                    + ", ".join(f"{k} — прогноз {v} с" for k, v in options.items()),
                )
        if self.offer and self.now > self.offer["expires"] + 1e-8:
            self.emit("EXPIRED", "no_reply", message="Истекло время ответа.")
            self.offer = None
            if self.trip.on_silence == "hold":
                self.help("reply_timeout")
                return self.hold()
            self.state = "WAIT_ORIGINAL"
        if self.state == "WAIT_ORIGINAL":
            if self.arrived is None:
                self.arrived = self.now
            if self.now - self.arrived > self.window:
                self.help("original_still_blocked")
            return self.hold()
        cap = 2.0
        if self.offer:
            if self.mode == "hold":
                cap = 0.0
            elif self.mode == "preserve":
                cap = min(2.0, free / max(0.5, self.offer["expires"] - self.now + 0.5))
            if self.scene.following and self.mode == "preserve" and free > 1.0:
                cap = max(cap, min(1.5, free / 2))
            if self.mode == "replan":
                cap = min(2.0, 0.8 * remaining)
            self.note(
                I.PRESERVE if cap else I.DEFER,
                "awaiting_reply",
                options=options,
                message="Ожидаю подтверждения варианта.",
            )
            self.emit(
                "WINDOW",
                "reply_pending",
                cap=round(cap, 3),
                options=options,
                following=self.scene.following,
                check_s=check_s,
                last_reply_in={
                    k: round(
                        max(
                            0,
                            min(
                                self.offer["expires"] - self.now,
                                free / max(0.1, abs(ego.velocity)) - check_s
                                if abs(ego.velocity) > 0.1
                                else self.window,
                                self.trip.drop_by - self.now - v
                                if self.trip.drop_by is not None
                                else self.window,
                            ),
                        ),
                        3,
                    )
                    for k, v in options.items()
                },
                seconds_at_speed=round(free / max(0.1, ego.velocity), 3)
                if ego.velocity > 0.1
                else None,
                slack={
                    k: None if self.trip.drop_by is None else self.trip.drop_by - self.now - v
                    for k, v in options.items()
                },
            )
        return self.drive(self.common, cap)

    def hold(self):
        e = self.ego
        return self.output(np.array([[e.x, e.y, e.theta], [e.x + 0.01, e.y, e.theta]]), 0, 0.0)

    def output(self, poses, index, speed):
        plan = LocalPlan(path=list(map(tuple, poses[:, :2])), velocity=[speed] * len(poses))
        plan.parking_poses = poses
        plan.parking_progress = index
        plan.parking_direction = 1
        plan.behavior_state = self.state
        return plan

    def drive(self, poses, cap=2.0):
        ego = self.ego
        distances = np.linalg.norm(poses[:, :2] - [ego.x, ego.y], axis=1)
        index = int(distances.argmin())
        if distances[index] > 0.5:
            self.help("route_tracking")
            return self.hold()
        try:
            check_road(poses[index : index + 96 : 3], self.site.area, ego, self.scene.obstacles)
        except ValueError:
            if self.wait_since is None:
                self.wait_since = self.now
            if self.now - self.wait_since >= self.window:
                self.help("blocked_after_commit")
            else:
                self.note("WAIT", "path_occupied", message="Впереди препятствие.")
            return self.hold()
        self.wait_since = None
        if self.scene.visible_m is not None:
            if not math.isfinite(self.scene.visible_m) or self.scene.visible_m < ego.length / 2 + 1:
                self.note(I.DEFER, "insufficient_visibility", message="Не вижу свободного пути.")
                return self.hold()
            if self.scene.visible_m < 8:
                cap = min(0.4, cap)
                self.note(I.CREEP, "limited_view", visible=self.scene.visible_m)
        if distances[-1] < 0.13:
            # Lateral tracking error must not drive the speed command through a stop.
            if abs(ego.velocity) >= 0.02:
                return self.hold()
            if self.state == "TO_DROP":
                if self.arrived is None:
                    self.arrived = self.now
                if self.now - self.arrived >= 1:
                    self.dropped = True
                    self.drop_time = self.now
                    self.emit("DROPPED", "simulated_dwell", target=self.target)
                    self.state = "TO_BAYS" if self.trip.park else "COMPLETE"
            elif self.state == "TO_BAYS":
                self.state = "SELECT"
            return self.hold()
        if index == len(poses) - 1:
            self.help("missed_endpoint")
            return self.hold()
        return self.output(poses, index, min(cap, 0.8 * float(distances[-1])))

    def progress(self):
        p = self.parking
        if not p or p.poses is None:
            return 0.0
        lengths = [distance(ps) for _, ps in p._segments]
        return (sum(lengths[: p._segment]) + distance(p.poses[: p._progress + 1])) / sum(lengths)

    def select(self):
        if abs(self.ego.velocity) > 0.02:
            return self.hold()
        for key in self.bays():
            b = self.site.bays[key]
            p = ParkingPlanner(self.route, self.pm)
            p.rear_offset = self.rear_offset
            p.request_parking(b.request(self.site.area))
            p.update_obstacles(self.scene.obstacles, self.now)
            p.replan()
            if p.poses is None or p.state == "PARKING_BLOCKED":
                self.emit("REJECT", p.reason, bay=key)
                continue
            if self.trip.bay != key:
                self.trip = self.trip.revise(bay=key)
                self.log.mission(self.now, self.trip)
            self.parking = p
            self.selected = key
            self.state = "PARKING"
            self.emit("PARK", "feasible", bay=key, mode=b.mode)
            return p.get_local_plan()
        self.help("no_confirmed_bay")
        return self.hold()

    def stopped(self):
        if abs(self.ego.velocity) > 0.02:
            return self.hold()
        self.emit("CANCELLED", "standstill_ack", message="Манёвр отменён после остановки.")
        if not self.pending:
            self.state = "CANCELLED"
            return self.hold()
        self.trip, self.pending = self.pending, None
        self.log.mission(self.now, self.trip)
        if self.trip.bay not in self.bays():
            self.help("replacement_unavailable")
            return self.hold()
        if self.reuse:
            try:
                request, solution, length = rollback(
                    self.parking, self.site.area, self.scene.obstacles
                )
                self.parking.install_solution(request, solution, self.scene.obstacles, self.now)
            except ValueError as err:
                self.help(str(err))
                return self.hold()
            self.state = "RETURNING"
            self.emit(I.RETURN, "validated_prefix", metres=length)
        else:
            self.state = "SELECT"
        return self.hold()

    rolling_command = ROLL_COMMAND

    def merge_admission(
        self,
        lane,
        pose,
        yaw,
        extent,
        boxes,
        remaining,
        limit,
        clear,
        *,
        rolling_speed=None,
        elapsed=0.0,
    ):
        """Evaluate only current observations, independently of the traffic script."""
        gap = assess_merge(
            lane,
            pose,
            yaw,
            extent,
            boxes,
            remaining,
            limit,
            rolling_speed=rolling_speed,
            elapsed=elapsed,
        )
        if rolling_speed is not None and self.state == "REJOIN":
            return gap, clear and gap.reason == "gap_available"
        launch = LAUNCH_S if rolling_speed is None else ROLL_DELAY
        return gap, self.merge_gate.allow(self.now, gap, clear, launch=launch)

    def rejoin_plan(self):
        """Adapters must validate a return corridor before supplying any motion."""
        self.help("no_return_adapter")
        return self.hold()

    def step_mission(self):
        if self.state in ("COMPLETE", "ASSISTANCE", "CANCELLED", "IDLE"):
            return self.hold()
        if self.state == "STOPPING":
            if not self.pending or (self.fresh() and self.scene.pedestrian_m is None):
                return self.stopped()
            self.note("WAIT", "cancel_pending", message="Жду подтверждения свободного пути.")
            return self.hold()
        if (
            not self.dropped and self.trip.drop_by is not None and self.now > self.trip.drop_by
        ) or (self.trip.park_by is not None and self.now > self.trip.park_by):
            self.help("deadline_expired")
            return self.hold()
        if self.state in ("REJOIN_WAIT", "REJOIN") and self.now - self.rejoin_since > 24:
            self.help("return_timeout")
            return self.hold()
        context = BehaviorContext(
            self.now,
            self.scene.stamp if self.scene else -1,
            self.fresh(),
            yield_required=self.scene is not None and self.scene.pedestrian_m is not None,
            parking_requested=self.state in ("SELECT", "PARKING", "RETURNING"),
        )
        action, _ = self.policy.choose(
            context,
            {
                BehaviorAction.WAIT: ActionAssessment(True, True, "hold"),
                BehaviorAction.YIELD: ActionAssessment(True, context.yield_required, "crossing"),
                BehaviorAction.FOLLOW: ActionAssessment(
                    True, context.healthy and not context.parking_requested, "route"
                ),
                BehaviorAction.PARK: ActionAssessment(
                    True, context.healthy and context.parking_requested, "check_geometry"
                ),
                BehaviorAction.BYPASS: ActionAssessment(False, False, "no_passing_route"),
            },
        )
        if action.action in (BehaviorAction.WAIT, BehaviorAction.YIELD):
            if action.action == BehaviorAction.YIELD:
                self.note(
                    "YIELD",
                    "crossing",
                    message=f"Пешеход на переходе в {self.scene.pedestrian_m:.1f} м.",
                    distance=self.scene.pedestrian_m,
                    bypass_reason="Объезд запрещён на этом участке."
                    if self.scene.passing_forbidden
                    else "Объезд не проверен.",
                )
            else:
                self.note("WAIT", "stale", message="Нет актуальных наблюдений.")
            return self.hold()
        if self.last_action and self.last_action[1] in ("crossing", "stale"):
            self.emit(
                "RESUME", "observation_restored", message="Путь снова проверяется по свежим данным."
            )
            self.last_action = None
        if self.state in ("REJOIN_WAIT", "REJOIN"):
            if self.state == "REJOIN_WAIT" and abs(self.ego.velocity) >= 0.05:
                return self.hold()
            return self.rejoin_plan()
        if self.state in ("APPROACH", "WAIT_ORIGINAL"):
            return self.decide()
        if self.state == "TO_DROP" and self.target in self.scene.unknown:
            self.note("WAIT", "unknown_stop", message="Нет подтверждения доступности входа.")
            return self.hold()
        if self.state == "TO_DROP":
            if not self.near_committed and self.review_near_stop():
                return self.hold()
            if self.near_committed:
                if self.scene.pull_in_blocked:
                    if self.pull_in_wait is None:
                        self.pull_in_wait = self.now
                    self.note("WAIT", "pull_in_blocked", message="Заезд занят. Жду освобождения.")
                    if self.now - self.pull_in_wait >= self.window:
                        self.help("persistent_pull_in_obstruction")
                    return self.hold()
                if self.pull_in_wait is not None:
                    self.emit("RESUME", "pull_in_clear")
                    self.pull_in_wait = None
                    self.last_action = None
                if self.target in (self.scene.occupied_exits or ()):
                    self.note("WAIT", "bay_occupied", message="Карман занят, жду освобождения.")
                    return self.hold()
                return self.drive(self.routes[self.target][0])
            if self.review_exit():
                return self.hold()
            if self.ego.x < self.site.fork and self.target not in self.choices():
                self.state = "APPROACH"
                return self.decide()
            return self.drive(self.routes[self.target][0])
        if self.state == "TO_BAYS":
            return self.drive(self.routes[self.target][1])
        if self.state == "SELECT":
            return self.select()
        p = self.parking
        if self.state == "PARKING" and self.selected in self.scene.unknown:
            self.note("WAIT", "unknown_bay", message="Не вижу выбранное место.")
            return self.hold()
        p.update_obstacles(self.scene.obstacles, self.now)
        p.replan()
        if p.state == "PARKED":
            if self.state == "RETURNING":
                self.state = "SELECT"
                self.emit("RETURNED", "standstill_ack")
            else:
                self.state = "COMPLETE"
                self.emit("PARKED", "body_in_bay", bay=self.selected)
            return self.hold()
        if p.state == "PARKING_BLOCKED":
            self.help(p.reason)
            return self.hold()
        return p.get_local_plan()

    def replan(self, perception_model=None, sensors=None):
        if perception_model is not None:
            self.pm = perception_model
        self.now = float(self.pm.simulation_time)
        before = self.state
        self._plan = self.step_mission()
        if before != self.state:
            self.emit("PHASE", "transition", previous=before, state=self.state)

        self.last_revision = self.trip.version if self.trip else None
        return self._plan

    def get_local_plan(self):
        return self._plan

    def close(self):
        self.worker.close()
