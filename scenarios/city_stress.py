"""Two-lane CARLA stress fixture. Uses measured road-frame points and ego odometry."""

import math
from collections import deque
from dataclasses import dataclass

import numpy as np

from ..perception.street_tracks import StreetTracker
from ..planning.behavior_policy import (
    ActionAssessment,
    BehaviorAction,
    BehaviorContext,
    RuleBehaviorPolicy,
)
from ..planning.fork_recovery import RecoveryGate
from ..planning.predictive_behavior import PredictiveReview, forecast

DT = 0.05
WIDTH = 3.5
GOAL = 165.0
# Origin x/y, heading (degrees), nearest opposite lane centre.
ROADS = {
    "Town05_Opt": (17.17577362, -0.99249011, 179.86053467, -3.5),
    "Town03_Opt": (238.34503174, -132.64851379, 91.39320374, -7.0),
}
MODES = ("clean", "lag", "loss")
EVENTS = ("crossing", "closure")
SPEEDS = (20, 40, 60)
SEEDS = (0, 1)


@dataclass(frozen=True)
class Case:
    town: str
    speed: int
    seed: int
    event: str
    mode: str
    cruise_bypass: bool = False
    short_lookahead: bool = False

    @property
    def second_station(self):
        offset = max(45, horizon(self.cruise) + 6) if self.cruise_bypass else 45
        return self.station + offset + self.seed

    @property
    def passing_start(self):
        return 85 if self.cruise_bypass else 36

    @property
    def key(self):
        return f"{self.town}-{self.speed}-{self.seed}-{self.event}-{self.mode}"

    @property
    def cruise(self):
        return self.speed / 3.6

    @property
    def cue(self):
        return 22 + self.seed * 3 + (15 if self.speed >= 40 else 0)

    @property
    def station(self):
        if self.event in ("closure", "pass"):
            return self.cue + 62
        return self.cue + 10 + 0.65 * self.cruise + self.cruise**2 / 8 + self.seed


class Channel:
    """Deliver full scans in acquisition order, with a separate missing-scan arm."""

    def __init__(self, mode):
        self.delay = 5 if mode == "lag" else 0
        self.loss = mode == "loss"
        self.queue = deque(maxlen=1 + self.delay)

    def deliver(self, frame, scan, since_event):
        if self.loss and since_event is not None and 0 <= since_event < 20:
            return None
        self.queue.append((frame, scan))
        return self.queue[0] if len(self.queue) > self.delay else None


def horizon(speed):
    return 13 + 0.8 * speed + speed**2 / 8


def change_length(speed):
    return max(22, 2.6 * speed)


def smooth(t):
    t = min(max(t, 0), 1)
    return t * t * (3 - 2 * t)


class CityTrial:
    """Closed-course controller for a known pair of straight, parallel lanes."""

    def __init__(self, cruise, *, cruise_bypass=False, short_lookahead=False, predictive=False):
        self.tracker = StreetTracker() if predictive else None
        self.review = PredictiveReview() if predictive else None
        self.short_lookahead = short_lookahead
        self.bypass_limit = cruise if cruise_bypass else 9.0
        self.cruise = cruise
        self.policy = RuleBehaviorPolicy()
        self.gate = RecoveryGate()
        self.phase = "approach"
        self.start = self.offset = 0.0
        self.length = 1.0
        self.held = 0
        self.confirmed = 0
        self.last_face = None
        self.next_scan = None
        self.obstructed = False
        self.open_scans = 0
        self.return_scans = 0
        self.passed_face = None
        self.rear_scans = 0
        self.distant_faces = deque(maxlen=8)
        self.exit_faces = deque(maxlen=6)
        self.cancel_scans = 0
        self.recovery_speed = None

    def _moving_exit(self, tracks, seen, s, gap, speed):
        """Require a fresh, receding rear face and a matching longitudinal track.

        This only admits a proposal to leave the bypass. It cannot authorize
        following the lead, release a stop latch or bypass the swept-path test.
        """
        if gap is None or gap < max(24, horizon(speed)) or speed <= 0.1:
            self.exit_faces.clear()
            return None
        face = s + gap
        self.exit_faces.append(face)
        if len(self.exit_faces) < self.exit_faces.maxlen:
            return None
        advances = np.diff(self.exit_faces)
        if not np.all((advances > 0.08) & (advances < 1.25)):
            return None
        matches = [
            t
            for t in tracks
            if t.stamp == seen * DT and abs(t.y - WIDTH) < 1.0 and abs(t.x - t.half_x - face) < 0.65
        ]
        if len(matches) != 1:
            return None
        obj = matches[0]
        if obj.vx < max(2, speed) or abs(obj.vy) > 1.0:
            return None
        return obj

    def lateral(self, station):
        dest = WIDTH if self.phase == "bypass" else 0.0
        return self.offset + (dest - self.offset) * smooth((station - self.start) / self.length)

    def decide(self, frame, pose, packet):
        s, d, yaw, v = pose
        seen, cloud = packet if packet is not None else (-1, None)
        fresh = cloud is not None and len(cloud) >= 10 and 0 <= frame - seen <= 6
        occupied = False
        need_yield = False
        ready = False
        resume = False
        cancel = False
        limit = self.cruise
        predictive = self.tracker is not None
        if predictive and self.phase == "approach":
            # After a blackout, rebuild the approach speed gradually while
            # reacquiring crossing traffic. Never accelerate on a missing scan.
            if not fresh:
                self.recovery_speed = max(2.0, v)
            elif self.recovery_speed is not None:
                self.recovery_speed += 1.5 * DT
                limit = min(limit, self.recovery_speed)
                if self.recovery_speed >= self.cruise:
                    self.recovery_speed = None
        else:
            self.recovery_speed = None
        gap = None
        moving_exit = None
        tracks = ()
        if not fresh or seen != self.next_scan:
            self.confirmed = 0
            self.open_scans = 0
            self.return_scans = self.rear_scans = 0
            self.distant_faces.clear()
            self.exit_faces.clear()
            self.cancel_scans = 0
        self.next_scan = seen + 1 if fresh else None
        if fresh:
            if predictive:
                tracks = self.tracker.observe(seen * DT, cloud, s)
            x, y = cloud.T
            ahead = x - s
            main = np.abs(y) < 1.65
            side = np.abs(y - WIDTH) < 1.65
            if self.phase == "approach":
                # Thin cross sections (including walkers) receive priority over passing.
                nearby = (
                    (ahead > 0)
                    & (ahead < max(horizon(v), change_length(v) + 16, 70 if self.held else 0))
                    & (np.abs(y) < WIDTH / 2)
                )
                if nearby.sum() >= 2:
                    gap = float(ahead[nearby].min())
                    # Classify the whole visible face. Clipping it at the speed-dependent
                    # trigger distance can turn a car into a few isolated returns.
                    face = y[(ahead >= gap) & (ahead < gap + 1.8) & (np.abs(y) < WIDTH / 2)]
                    wide = np.ptp(face) > 1.05 and abs(np.median(face)) < 0.8
                    if not wide or self.last_face is None or abs(self.last_face - (s + gap)) > 0.5:
                        self.confirmed = 0
                    self.last_face = s + gap
                    if wide:
                        self.confirmed += 1
                    # Reassess a previous yield only with persistent evidence of
                    # a stationary obstruction. A missing scan breaks the vote.
                    if self.confirmed >= 6 and v < 0.1 and gap >= change_length(v):
                        self.held = 0
                    # A pass must leave enough road to clear a car and merge
                    # back before the route ends. Keep following a moving lead.
                    room = s + gap + 11 + change_length(v) <= GOAL
                    if not wide or self.held or not room:
                        self.rear_scans = 0
                    if predictive and not room and wide and not self.held:
                        # Leave braking distance to the visible face even if
                        # it lies beyond the destination.
                        limit = min(limit, max(0.0, math.sqrt(8 * max(gap - 4, 0) + 9) - 4.2))
                        if limit < 0.5:
                            self.held = 8
                    elif wide and not self.held:
                        occupied = True
                        adjacent = ahead[side & (ahead > -8) & (ahead < change_length(v) + 10)]
                        ready = not adjacent.size
                        if predictive:
                            # Advance in our own lane to make room ahead of a
                            # queued neighbour alongside or behind us. Do not merge alongside it.
                            alongside_or_behind = bool(adjacent.size and adjacent.max() < 1.5)
                            self.rear_scans = self.rear_scans + 1 if alongside_or_behind else 0
                            if (
                                self.rear_scans >= 8
                                and self.confirmed >= 8
                                and gap > 25
                                and v < 3
                                and abs(d) < 0.3
                                and abs(yaw) < 0.1
                                and not np.any((ahead > -3) & (ahead < 10) & (np.abs(y - d) < 2))
                                and adjacent.max() >= -5
                            ):
                                occupied = False
                                limit = min(limit, 2.0)
                            elif (
                                self.rear_scans >= 8
                                and self.confirmed >= 8
                                and gap >= change_length(v)
                                and adjacent.max() < -5.0
                            ):
                                ready = True
                    elif gap <= horizon(v) or self.held:
                        self.held = 8
                else:
                    self.confirmed = 0
                    self.rear_scans = 0
                need_yield = self.held > 0
                # A crossing may clear and expose a distant, sparsely sampled
                # vehicle. Do not renew the original yield forever on those
                # returns. Reobserve from our lane with the yield still latched.
                if (
                    predictive
                    and need_yield
                    and gap is not None
                    and gap > 26
                    and v < 3
                    and abs(d) < 0.3
                    and abs(yaw) < 0.1
                    and not np.any((ahead > -3) & (ahead < 10) & (np.abs(y - d) < 2))
                ):
                    self.distant_faces.append(s + gap)
                    if len(self.distant_faces) == 8 and np.ptp(self.distant_faces) < 0.5:
                        need_yield = False
                        limit = min(limit, 2.0)
                else:
                    self.distant_faces.clear()
                self.held = max(0, self.held - 1)
            elif self.phase == "bypass":
                hits = ahead[side & (ahead > 0) & (ahead < 65)]
                if hits.size >= 3:
                    gap = float(hits.min())
                    self.obstructed |= gap < max(24, horizon(v))
                # A crossing vehicle can clear the bypass while we brake.
                # Require consecutive scans at rest before releasing the latch.
                if self.tracker is not None and self.obstructed:
                    open_lane = v < 0.1 and not np.any(side & (ahead > 0) & (ahead < 38))
                    self.open_scans = self.open_scans + 1 if open_lane else 0
                    if self.open_scans >= 10:
                        self.obstructed = False
                        self.open_scans = 0
                occupied = self.obstructed
                clear = not np.any(main & (ahead > -9) & (ahead < 38))
                # If the obstacle moved away before we even started turning,
                # we are still in our lane. A queued follower behind us does
                # not prevent going straight. Never use this after departure.
                at_start = (
                    predictive
                    and v < 0.1
                    and abs(s - self.start) < 0.4
                    and abs(d) < 0.15
                    and abs(yaw) < 0.05
                    and not np.any((ahead > -2.5) & (ahead < 38) & (np.abs(y) < 2))
                )
                self.cancel_scans = self.cancel_scans + 1 if at_start else 0
                cancel = self.cancel_scans >= 10
                if cancel:
                    occupied = False
                # Normal completion of a pass is separate from emergency
                # recovery. Wait until the rear has cleared the obstruction.
                if predictive and self.passed_face is not None:
                    past = s > self.passed_face + 10 and s >= self.start + self.length
                    room = not np.any(main & (ahead > -10) & (ahead < change_length(v) + 10))
                    aligned = past and room and abs(d - WIDTH) < 0.45
                    eligible = aligned and gap is None and not occupied
                    self.return_scans = self.return_scans + 1 if eligible else 0
                    moving_exit = self._moving_exit(tracks, seen, s, gap if aligned else None, v)
                    resume = self.return_scans >= 6
                    if moving_exit is not None:
                        # Keep the blockage latch intact if the proposal is vetoed.
                        occupied = False
                        resume = True
                identity = (round((s + gap) / 3), 0) if gap is not None else ()
                ready = self.gate.update(
                    seen,
                    blocked=occupied and gap is not None,
                    stopped=v < 0.1,
                    clear=clear,
                    identity=identity,
                )
            else:
                # The former bypass stays occupied. Guard the destination lane.
                need_yield = np.any(main & (ahead > 0) & (ahead < horizon(v)))
        else:
            self.gate.update(frame, blocked=False, stopped=False, clear=False, identity=())
        committed = self.phase == "bypass" and not cancel
        context = BehaviorContext(
            frame * DT, seen * DT, fresh, blocked=occupied, yield_required=need_yield
        )
        assessments = {a: ActionAssessment(True, True, "ready") for a in BehaviorAction}
        if committed and occupied:
            assessments[BehaviorAction.BYPASS] = ActionAssessment(True, False, "blocked_exit")
            assessments[BehaviorAction.FOLLOW] = ActionAssessment(
                True, ready, "rejoin_clear" if ready else "wait_for_gap"
            )
        elif committed and resume:
            assessments[BehaviorAction.FOLLOW] = ActionAssessment(True, True, "resume_follow")
        elif not committed and occupied and not ready:
            assessments[BehaviorAction.BYPASS] = ActionAssessment(True, False, "occupied_lane")
        decision, _ = self.policy.choose(
            context, assessments, BehaviorAction.BYPASS if committed else None
        )
        phase, start, offset, length = self.phase, self.start, self.offset, self.length
        if cancel and decision.action == BehaviorAction.FOLLOW:
            phase = "approach"
        if decision.action == BehaviorAction.BYPASS and not committed:
            phase = "bypass"
        if decision.reason in ("return_to_route", "resume_after_interruption"):
            phase = "rejoin"
        if phase != self.phase:
            start, offset, length = s, d, change_length(v)
        target = min(self.cruise, self.bypass_limit) if phase == "bypass" else self.cruise
        if phase == "rejoin" and s - start < length:
            target = min(target, 7.0)
        target = min(target, limit)
        diagnostic = {}
        if self.tracker is not None:
            stamp = seen * DT if fresh else None
            conflict = None
            maneuver = phase != self.phase or s < start + length and phase != "approach"
            if decision.action not in (BehaviorAction.WAIT, BehaviorAction.YIELD):
                dest = WIDTH if phase == "bypass" else 0.0

                def lateral(station):
                    return offset + (dest - offset) * smooth((station - start) / length)

                conflict = forecast(
                    pose, lateral, target, tracks, frame * DT, horizon=5.0 if maneuver else 4.0
                )
            diagnostic = dict(proposal=decision.reason, candidate=phase, tracks=len(tracks))
            if moving_exit is not None and resume:
                diagnostic.update(moving_exit=vars(moving_exit), exit_faces=list(self.exit_faces))
            if conflict:
                obj = self.tracker.tracks[conflict.key]
                diagnostic.update(ttc=conflict.seconds, risk=vars(obj))
                # A downstream obstacle beyond the lane change and beyond
                # braking range is watched as on a straight. The current
                # lateral motion still gets immediate veto protection.
                downstream = (
                    maneuver
                    and v > 0.1
                    and conflict.seconds > 2.5
                    and obj.x
                    + min(obj.vx, 0) * (conflict.seconds + frame * DT - obj.stamp)
                    - obj.half_x
                    > max(start + length + 8, s + horizon(v))
                )
                if downstream:
                    maneuver = False
                    diagnostic["downstream"] = True
                    if obj.vx == obj.vy == 0 and not self.review.paused:
                        # Fixed returns in the destination lane are already
                        # guarded by its occupancy mask at the braking horizon.
                        conflict = None
            decision = self.review.review(decision, conflict, stamp, maneuver=maneuver or v < 0.1)
        # During a veto keep tracking the current path under braking. A rejected
        # lane change must not alter the path used by the controller.
        if decision.action not in (BehaviorAction.WAIT, BehaviorAction.YIELD):
            if cancel:
                self.cancel_scans = self.open_scans = self.return_scans = 0
                self.obstructed = False
                self.passed_face = None
                diagnostic["cancel_before_turn"] = True
            if phase == "bypass" and not committed:
                self.passed_face = s + gap
            self.phase, self.start, self.offset, self.length = phase, start, offset, length
        look = max(4.0, min(12.0, 0.48 * v + 3))
        if self.short_lookahead and self.phase == "bypass":
            look = min(look, 8.0)
        stop = decision.action in {BehaviorAction.WAIT, BehaviorAction.YIELD}
        if predictive:
            # Start a distant yield with moderate braking while there is
            # reserve for sensor delay. Missing data and predictive vetoes
            # always keep full braking.
            gradual = (
                decision.reason == "right_of_way"
                and gap is not None
                and not self.review.paused
                and v > 1
                and gap > 6 + v * 0.85 + v * v / 8
            )
            diagnostic.update(
                stop_brake=0.38 if gradual else 0.75,
                speed_cap=limit,
                observation_count=len(self.distant_faces),
            )
        result = dict(
            phase=self.phase,
            action=decision.action.value,
            reason=decision.reason,
            seen=seen,
            gap=gap,
            **diagnostic,
        )
        return result, look, 0.0 if stop else target

    def step(self, frame, pose, packet):
        result, look, target = self.decide(frame, pose, packet)
        s, d, yaw, v = pose
        result.update(
            pedals(
                look,
                self.lateral(s + look) - d,
                yaw,
                v,
                target,
                stop_brake=result.get("stop_brake", 0.75),
            )
        )
        return result


def pedals(look, error, yaw, v, target, *, stop_brake=0.75):
    """Track one lookahead point in the CARLA road frame (right positive)."""
    steer = math.atan(4.9 * math.sin(math.atan2(error, look) - yaw) / math.hypot(look, error)) / 1.2
    stop = target == 0.0
    throttle = 0.0 if stop else min(0.85, max(0.0, 0.45 + 0.011 * target + 0.22 * (target - v)))
    brake = stop_brake if stop else min(0.32, max(0.0, (v - target - 1.2) * 0.13))
    return dict(throttle=throttle, brake=brake, steer=min(0.6, max(-0.6, steer)))
