"""Passenger drop-off stress test on a private, non-rendering CARLA instance."""

if not __name__.startswith("avlite.plugins."):
    import argparse
    import gzip
    import json
    import math
    import queue
    import random
    import time
    import traceback
    from collections import Counter
    from dataclasses import replace
    from pathlib import Path
    from types import SimpleNamespace

    import carla
    import numpy as np
    from _city_motion import (
        ExitProfile,
        JunctionExits,
        cleared_turn,
        crossing_occupied,
        following_limit,
        inside_bay,
        lane_room,
        next_green,
        path_clearance,
        pull_in_path,
        reachable_bay,
        rejoin_path,
        remaining_time,
        residual_wait,
        return_clear,
        select_bay,
        steering_path,
    )
    from check_passenger import sim

    DT = 0.05
    N = 145
    BAY_START = N - 38
    BAY_END = N - 23
    SWITCH = BAY_START - 3

    def xy(t):
        return np.array([t.x, t.y])

    def unit(yaw):
        a = math.radians(yaw)
        return np.array([math.cos(a), math.sin(a)])

    def pose(row, z=0.4):
        return carla.Transform(
            carla.Location(x=row[0], y=row[1], z=row[2] + z), carla.Rotation(yaw=row[3])
        )

    def street(data):
        front = data["back"][-(N + 1) :]
        names = ["main", "east", "central"]
        keys = sorted(range(len(data["angles"])), key=lambda j: abs(data["angles"][j]))
        if len(keys) == 3:
            keys[1:] = sorted(keys[1:], key=lambda j: -data["angles"][j])
        return {
            name: np.asarray(front + data["routes"][k][:78], float) for name, k in zip(names, keys)
        }

    class CityPlanner(sim.PassengerPlanner):
        """Use along-route station for the existing passenger decision layer.

        Positions in the control path are CARLA world XY. The scene is vector
        ground truth. This adapter does not implement city parking.
        """

        def __init__(self, paths, name, mode, drop_by=78):
            self.paths = paths
            pm = SimpleNamespace(ego_vehicle=SimpleNamespace(x=0.0, velocity=0.0, y=0.0, theta=0.0))
            site = SimpleNamespace(
                fork=N - 6,
                name=name,
                bays={},
                entrances=sim.campus().entrances,
                stops={key: tuple(value[-1, :2]) for key, value in paths.items()},
            )
            pts = [tuple(q[:2]) for q in paths["main"]]
            global_plan = sim.GlobalPlan(
                path=pts,
                start_point=pts[0],
                goal_point=pts[-1],
                trajectory=sim.TrajectoryTracker(path=pts, velocity=[10.0] * len(pts)),
            )
            super().__init__(global_plan, pm, site, mode=mode, background=False)
            # The approach stopping target and the last common steering
            # point differ. At rest the pursuit controller looks 3 samples
            # ahead. Its target must still be on the shared road.
            self.last_switch_station = N - 3.5
            self.routes = {k: (v, None) for k, v in paths.items()}
            self.common = paths["main"][: N + 1]
            self.start(sim.Trip("main", False, drop_by=drop_by))
            self.station = 0
            self.closed = set()
            self.cap = 0
            self.live_limit = 0
            self.route_ceiling = None
            self.motion = "hold"
            self.index = 0
            self.stopped_since = None

            self.queue_count = 0
            self.signal_wait = 0.0
            self.eta_risk = False
            self.bay_ready = False
            self.clear_of_turn = False
            self.return_path = None
            self.return_context = None
            self.returned_at = None
            self.rolling = False
            self.launch_profile = None
            self.crossing_green = False
            self.in_motion = []
            self.launch_start = None
            self.exit_profiles = {}
            self.return_end = None
            self.gap_checks = []

        def rejoin_plan(self):
            if self.return_context is None or self.previous_entrance in self.closed:
                self.help("return_unavailable")
                return self.hold()
            road, pos, yaw, extent, width, boxes = self.return_context
            boundary = N - 17
            i = self.index
            if self.return_path is None:
                plan = rejoin_path(road, i, pos, yaw, extent, width, boundary)
                if plan is None:
                    self.help("no_return_geometry")
                    return self.hold()
                self.return_path = plan
                self.return_end = i + 13
            if self.state == "REJOIN_WAIT":
                # A stopped queue leaves room to merge but may lack room
                # to brake from the higher launch speed. Reconfirm from
                # scratch whenever the chosen speed profile changes.
                profile = "accelerate" if self.rolling and not self.queue_count else "slow"
                if self.launch_profile != profile:
                    self.merge_gate = type(self.merge_gate)()
                    self.launch_profile = profile
            accelerate = self.launch_profile == "accelerate"
            if accelerate:
                clear = math.isinf(
                    path_clearance(
                        pos,
                        yaw,
                        self.ego.velocity,
                        self.return_path[i : boundary + 1],
                        extent,
                        boxes,
                    )
                )
            else:
                clear = return_clear(
                    road, self.return_path, i, pos, yaw, self.ego.velocity, extent, boxes, boundary
                )
            if self.state == "REJOIN_WAIT" or (accelerate and i < self.return_end):
                forward = unit(road[i, 3])
                remaining = float((road[self.return_end, :2] - pos) @ forward)
                speed = self.ego.velocity * math.cos(yaw - math.radians(road[i, 3]))
                gap, allowed = self.merge_admission(
                    road[i],
                    pos,
                    yaw,
                    extent,
                    boxes,
                    remaining,
                    self.live_limit,
                    clear,
                    rolling_speed=(0 if self.state == "REJOIN_WAIT" else speed)
                    if accelerate
                    else None,
                    elapsed=self.now - self.launch_start if self.launch_start is not None else 0,
                )
                reason = gap.reason
                if reason == "gap_available" and not allowed:
                    reason = "confirm_gap" if clear else "return_occupied"
                    if self.merge_gate.shrinking:
                        reason = "shrinking_gap"
                samples = self.gap_checks if self.state == "REJOIN_WAIT" else self.in_motion
                samples.append(
                    [
                        self.now,
                        reason,
                        gap.front_margin,
                        gap.rear_margin,
                        gap.horizon,
                        clear,
                        allowed,
                    ]
                )
                if not allowed:
                    self.launch_start = None
                    self.note(
                        "WAIT",
                        "return_occupied",
                        cause=reason,
                        message="Жду промежуток для возврата в полосу.",
                    )
                    return self.hold()
                if self.launch_start is None:
                    self.launch_start = self.now
            elif not clear:
                self.note("WAIT", "return_occupied", message="Полоса занята, жду свободного пути.")
                return self.hold()
            if self.state == "REJOIN_WAIT":
                self.emit("ROLLBACK", "return_corridor_clear", station=self.station)
                # Time spent waiting cannot expire the manoeuvre mid-lane.
                self.rejoin_since = self.now
                self.state = "REJOIN"
            if i >= self.return_end:
                room = lane_room(road[i - 4 : i + 5], [[*pos, yaw]], extent)[0]
                aligned = math.cos(yaw - math.radians(road[i, 3])) >= math.cos(math.radians(5))
                if room >= 0.1 and aligned:
                    self.returned_at = self.now
                    self.emit("RETURNED", "lane_verified", room=float(room), station=self.station)
                    self.near_committed = False
                    self.near_declined = True
                    self.commit(self.previous_entrance)
                    return self.hold()
                if i >= boundary - 1:
                    self.help("return_not_aligned")
                    return self.hold()
            self.cap = min(2.5 if self.merge_gate.traffic else 2.0, self.live_limit)
            if accelerate:
                self.cap = min(self.rolling_command, self.live_limit)
            return self.output(self.return_path[i : boundary + 1], 0, self.cap)

        def exit_profile(self, key):
            if key not in self.exit_profiles:
                self.exit_profiles[key] = ExitProfile(self.paths[key])
            return self.exit_profiles[key]

        def forecast(self, key):
            if key == "bay":
                return remaining_time(
                    self.station, len(self.paths[key]) - 1, N, 3.0, self.ego.velocity, False, 0, 0
                )
            if self.returned_at is not None:
                return self.exit_profile(key).forecast(
                    self.station,
                    self.live_limit,
                    self.ego.velocity,
                    self.signal_wait,
                    self.queue_count,
                    N,
                    ceiling=self.route_ceiling,
                )
            return remaining_time(
                self.station,
                len(self.paths[key]) - 1,
                N,
                self.live_limit,
                self.ego.velocity,
                key != "main",
                self.signal_wait,
                self.queue_count,
            )

        def choices(self):
            if self.station > N:
                return {}
            options = {}
            for key in self.paths:
                if key in self.closed or key == "bay":
                    continue
                eta, minimum = self.forecast(key)
                # An uncertain delay must not cancel a still reachable, accepted destination.
                bound = minimum if self.state == "TO_DROP" and self.target == key else eta
                if self.now + bound <= self.trip.drop_by:
                    options[key] = round(eta, 2)
            return options

        def review_exit(self):
            if (
                self.station < N
                and self.ego.velocity < 0.05
                and self.now + self.forecast(self.target)[1] > self.trip.drop_by
                and not any(k not in (self.scene.occupied_exits or ()) for k in self.choices())
            ):
                self.help("deadline_unreachable")
                return True
            return super().review_exit()

        def hold(self, *, at_drop=False):
            self.cap = 0
            self.launch_start = None
            if not at_drop:
                self.stopped_since = None
            self.motion = "hold"
            return super().hold()

        def drive(self, poses, cap=2.0):
            # The common segment ends at the branch. Treat 2 m/s, the
            # reference campus cruise, as an unrestricted road request.
            remaining = len(poses) - 1 - self.station
            self.motion = "drive"
            v = self.ego.velocity
            if self.state == "TO_DROP" and remaining < 0.65:
                if self.near_committed and not self.bay_ready:
                    self.stopped_since = None
                    return self.hold()
                if v < 0.05:
                    if self.stopped_since is None:
                        self.stopped_since = self.now
                    if self.now - self.stopped_since >= 1:
                        self.dropped = True
                        self.drop_time = self.now
                        self.emit("DROPPED", "simulated_dwell", target=self.target)
                        self.state = "COMPLETE"
                else:
                    self.stopped_since = None
                return self.hold(at_drop=True)
            self.stopped_since = None
            self.cap = self.live_limit
            if self.near_committed:
                self.cap = min(self.cap, 3.0)
            if self.offer and cap < 2:
                self.cap = cap
            if self.offer and self.mode == "preserve":
                left = max(0, self.site.fork - self.station - v * v / 6 - 0.4 * v - 1)
                self.cap = min(self.cap, left / max(0.5, self.offer["expires"] - self.now + 0.5))
            if self.state != "TO_DROP":
                remaining = self.site.fork - self.station
            # A firmer final approach avoids crawling for the last two metres.
            # The stop tolerance and mandatory dwell are unchanged.
            braking = 4.8 if self.state == "TO_DROP" else 4
            approach = remaining if self.state == "TO_DROP" else remaining * 0.86
            returning = self.returned_at is not None and self.state == "TO_DROP"
            if returning:
                self.cap = min(
                    self.cap,
                    self.exit_profile(self.target).cap(
                        self.station, cleared=self.clear_of_turn or self.station >= N + 27
                    ),
                )
                braking, approach = 7.0, 1.7 * remaining
                # The light trigger starts close to the junction. Approach
                # slowly enough to stop with the front behind the line.
                if self.station < N and not self.crossing_green:
                    self.cap = min(self.cap, 4.5)
            elif N - 30 < self.station < N + 27 and not self.clear_of_turn:
                self.cap = min(self.cap, 4.5 if self.target != "main" else 8.0)
            self.cap = min(self.cap, math.sqrt(braking * max(0, remaining - 0.4)), max(0, approach))
            ahead = poses[self.index : self.index + 55]
            return self.output(ahead, 0, self.cap) if len(ahead) > 1 else self.hold()

    def project(points, position):
        i = int(np.argmin(np.linalg.norm(points[:, :2] - position, axis=1)))
        return i, i + float((position - points[i, :2]) @ unit(points[i, 3]))

    def box(actor):
        b = actor.bounding_box
        return b.location.x, b.location.y, math.radians(b.rotation.yaw), b.extent.x, b.extent.y

    def observations(car, actors, shapes, path, i, radius=62, *, ids=None):
        pos = xy(car.get_location())
        boxes = []
        queue_count = 0
        for o in actors:
            tr = o.get_transform()
            origin = xy(tr.location)
            if np.linalg.norm(origin - pos) > radius:
                continue
            if o.id not in shapes:
                shapes[o.id] = box(o)
            ox, oy, angle, hl, hw = shapes[o.id]
            fwd = unit(tr.rotation.yaw)
            a = origin + ox * fwd + oy * np.array([-fwd[1], fwd[0]])
            vel = xy(o.get_velocity())
            boxes.append([*a, math.radians(tr.rotation.yaw) + angle, hl, hw, *vel])
            if ids is not None:
                ids.append(o.id)
            if i < min(N, len(path) - 1) and vel @ vel < 1.0:
                ahead = path[i + 1 : N + 1]
                j = int(np.argmin(np.linalg.norm(ahead[:, :2] - a, axis=1)))
                if np.linalg.norm(ahead[j, :2] - a) < 1.75 and fwd @ unit(ahead[j, 3]) > 0.7:
                    queue_count += 1
        return boxes, queue_count

    def control(
        car,
        path,
        i,
        limit,
        boxes,
        lights,
        ego_box,
        rear_offset=1.2,
        *,
        conflicts=None,
        resumed=False,
    ):
        p = car.get_transform()
        pos = xy(p.location)
        v = car.get_velocity().length()
        idx = min(len(path) - 1, i + int(np.clip(2.6 + 0.35 * v, 3, 10)))
        rear = pos - rear_offset * unit(p.rotation.yaw)
        vec = path[idx, :2] - rear
        delta = math.atan2(vec[1], vec[0]) - math.radians(p.rotation.yaw)
        steer = math.atan2(5.2 * math.sin(delta), max(1, np.linalg.norm(vec))) / 1.1
        reasons = []
        gap = path_clearance(
            pos, math.radians(p.rotation.yaw), v, path[i:], ego_box, boxes, conflicts=conflicts
        )
        if math.isfinite(gap):
            free = max(0, gap - 1.0 - 0.25 * v)
            bound = min(math.sqrt(5 * free), free * 0.92)
            if resumed:
                bound = following_limit(gap, v, math.radians(p.rotation.yaw), boxes, conflicts)
            if bound < limit:
                reasons.append("vehicle")
                limit = bound
        if lights:
            gap = max(0, N - 5 - i)
            limit = min(limit, math.sqrt(5 * gap), gap * 0.8)
            reasons.append("signal")
        error = limit - v
        throttle = 0.19 + error * 0.45
        if resumed and limit > 1.0:
            throttle = min(0.45, 0.22 + 0.025 * limit) + error * 0.58 if error >= 0 else 0
        ctl = carla.VehicleControl(
            steer=float(np.clip(steer, -1, 1)),
            throttle=float(np.clip(throttle, 0, 0.82)) if limit > 0.03 else 0.0,
            brake=float(np.clip(max(-0.32 * error, 0.65 if limit <= 0.03 else 0.0), 0, 1)),
        )
        return ctl, limit, reasons, gap

    def background(car, others, actors, walkers, stationary=()):
        fleet = [car, *others, *stationary, *(h for h, _ in walkers if h.is_alive)]
        positions = np.array([xy(o.get_location()) for o in fleet])
        for k, (veh, (path, cruise)) in enumerate(zip(others, actors), 1):
            pos = positions[k]
            yaw = veh.get_transform().rotation.yaw
            forward = unit(yaw)
            r = positions - pos
            ahead = r @ forward
            across = np.abs(r @ unit(yaw + 90))
            nearest = ahead[(ahead > 0.3) & (across < 1.95)].min(initial=100.0)
            i = np.argmin(np.linalg.norm(path[:, :2] - pos, axis=1))
            vec = path[min(i + 3, len(path) - 1), :2] - pos
            ang = math.atan2(vec[1], vec[0]) - math.radians(yaw)
            target = min(cruise, max(0, nearest - 5.4) * 0.85, max(0, len(path) - 2 - i))
            if veh.is_at_traffic_light() and str(veh.get_traffic_light_state()) in (
                "Red",
                "Yellow",
            ):
                target = 0
            err = target - veh.get_velocity().length()
            veh.apply_control(
                carla.VehicleControl(
                    steer=float(max(-1, min(1, 0.85 * math.sin(ang)))),
                    throttle=float(min(0.58, max(0, 0.12 + 0.23 * err))) if target else 0.0,
                    brake=float(min(1, max(0, -0.26 * err))) if target else 0.83,
                )
            )

    def observe_signals(world, junction):
        """Optional infrastructure observations. No change of traffic light states."""
        lights = [
            light
            for light in world.get_actors().filter("traffic.traffic_light*")
            if np.linalg.norm(xy(light.get_location()) - junction) < 65
        ]
        starts = {light.id: [] for light in lights}
        green = set()

        def observe():
            frame = world.get_snapshot().frame
            for light in lights:
                if light.get_state() != carla.TrafficLightState.Green:
                    green.discard(light.id)
                elif light.id not in green:
                    if frame > first_frame:
                        starts[light.id].append(frame)
                    green.add(light.id)
            return frame

        first_frame = world.get_snapshot().frame
        observe()
        for _ in range(round(200 / DT)):
            if all(len(times) >= 3 for times in starts.values()):
                break
            world.tick(30)
            observe()
        return starts, observe

    def survey_bay(m, road, ego_box, shift):
        start, end = BAY_START - shift, BAY_END - shift
        centers, widths = [], []
        for row in road[start : end + 4]:
            wp = m.get_waypoint(carla.Location(*row[:3]))
            if not wp or (wp.road_id, wp.lane_id) != tuple(row[5:7]) or wp.is_junction:
                return None
            lane = wp.get_right_lane()
            if not lane or lane.lane_type != carla.LaneType.Parking or lane.is_junction:
                return None
            centers.append(xy(lane.transform.location))
            widths.append(lane.lane_width)
        return pull_in_path(road, start, end, centers[:-3], widths[:-3], ego_box)

    def approach_light(world, road):
        row = road[N - 5]
        matches = [
            light
            for light in world.get_actors().filter("traffic.traffic_light*")
            if np.linalg.norm(xy(light.get_location()) - row[:2]) < 65
            and any(
                (wp.road_id, wp.lane_id) == tuple(row[5:7])
                and np.linalg.norm(xy(wp.transform.location) - row[:2]) < 12
                for wp in light.get_stop_waypoints()
            )
        ]
        return matches[0] if len(matches) == 1 else None

    def parked_boxes(world, destination):
        result = []
        for label in ("Car", "Truck", "Bus", "Motorcycle", "Bicycle"):
            for b in world.get_level_bbs(getattr(carla.CityObjectLabel, label)):
                if (
                    np.linalg.norm(xy(b.location) - destination[:2]) < 50
                    and abs(b.location.z - destination[2]) < 3
                ):
                    result.append(
                        [
                            *xy(b.location),
                            math.radians(b.rotation.yaw),
                            b.extent.x,
                            b.extent.y,
                            0,
                            0,
                        ]
                    )
        return result

    def trial(client, w, m, points, spec, paths, save):
        owned = []
        others = []
        walkers = []
        contacts = queue.Queue()
        rng = random.Random(spec["seed"])
        bps = w.get_blueprint_library()

        def spawn(kind, tr, role=None):
            bp = bps.find(kind)
            if role:
                bp.set_attribute("role_name", role)
            obj = w.try_spawn_actor(bp, tr)
            if obj:
                owned.append(obj)
            return obj

        p = CityPlanner(paths, m.name, spec["mode"], spec.get("drop_by", 78))
        p.route_ceiling = spec["speed"] / 3.6
        p.rolling = spec.get("rolling", False)
        control_paths = {key: steering_path(path) for key, path in paths.items()}
        shapes = {}
        eta_samples = []
        blocker_id = None
        queue_vehicle = queue_id = None
        exit_changes = []
        rows = []
        samples = []
        hits = []
        start = time.monotonic()
        try:
            road = paths["main"]
            incident = spec.get("incident")
            event = None
            hazard = None
            hazard_samples = []
            stream = []
            stream_samples = []
            constraint_samples = []
            car = spawn("vehicle.audi.a2", pose(road[0], 0.6), "hero")
            if not car:
                raise RuntimeError("hero spawn failed")
            car.apply_control(carla.VehicleControl(brake=1.0))
            for _ in range(18):
                w.tick(30)
            ego_box = box(car)
            exits = JunctionExits(control_paths, N, ego_box)
            bay, checks, switch = None, [], SWITCH
            signal = None
            parked = []
            staged = []
            staged_boxes = []
            bay_paths = {}
            bay_changes = []
            if spec.get("near_stop"):
                # The level query can also include spawned vehicles. Keep
                # scripted actors out of the permanent map snapshot.
                parked = parked_boxes(w, road[BAY_END])
                candidates = [
                    (shift, survey_bay(m.geometry, road, ego_box, shift))
                    for shift in range(spec.get("first_shift", 0), 19, 3)
                ]
                after_survey = spec.get("park_after_survey", False)
                if after_survey:
                    bay, checks = select_bay(candidates, ego_box, parked)
                # Place real stationary actors. Observe their settled poses, never
                # use the requested count to infer which bay is accessible.
                for shift, candidate in candidates[::2][: spec.get("parked_cars", 0)]:
                    if candidate is None:
                        raise RuntimeError(f"No parking lane at shift {shift} m")
                    obj = spawn("vehicle.audi.a2", pose(candidate[-1]))
                    if obj is None:
                        raise RuntimeError(f"Could not occupy parking lane at shift {shift} m")
                    obj.apply_control(carla.VehicleControl(hand_brake=True))
                    staged.append(obj)
                if staged:
                    for _ in range(30):
                        w.tick(30)
                staged_boxes, _ = observations(car, staged, shapes, road, 0, radius=150)
                if len(staged_boxes) != len(staged) or any(
                    a.get_velocity().length() >= 0.05 for a in staged
                ):
                    raise RuntimeError("Parking lane setup did not settle")
                if not after_survey:
                    bay, checks = select_bay(candidates, ego_box, parked + staged_boxes)
                bay_paths = {
                    SWITCH - shift: (path, steering_path(path))
                    for shift, path in candidates
                    if path is not None
                }
                print("survey", checks)
            if bay is not None:
                switch -= checks[-1]["shift_m"]
                paths["bay"] = bay
                p.routes["bay"] = (bay, None)
                control_paths["bay"] = bay_paths[switch][1]
                signal = approach_light(w, road)
                print("bay", bay[-1, :2], "static", len(parked), "signal", signal and signal.id)
            cycles = {}
            phase_samples = []
            bay_samples = []
            phase_start = None
            if spec.get("observe_signals"):
                cycles, observe = observe_signals(w, road[N, :2])
                print("observed green starts", {k: len(v) for k, v in cycles.items()}, flush=True)
            if spec.get("align_green"):
                if signal is None:
                    signal = approach_light(w, road)
                if not signal or not cycles.get(signal.id):
                    raise RuntimeError("Cannot align the approach light")
                for _ in range(round(100 / DT)):
                    if cycles[signal.id][-1] == w.get_snapshot().frame:
                        break
                    w.tick(30)
                    observe()
                else:
                    raise RuntimeError("No green transition during phase alignment")
                phase_start = cycles[signal.id][-1]
            sensor = w.spawn_actor(
                bps.find("sensor.other.collision"), carla.Transform(), attach_to=car
            )
            sensor.listen(
                lambda e: contacts.put(
                    (e.frame, e.other_actor.type_id, e.normal_impulse.length(), e.other_actor.id)
                )
            )
            owned.append(sensor)
            if spec.get("queue_exit"):
                location = paths[spec["queue_exit"]][N + 19]
                queue_vehicle = spawn("vehicle.audi.a2", pose(location))
                if queue_vehicle is None:
                    raise RuntimeError("Could not stage the stopped vehicle")
                queue_vehicle.apply_control(carla.VehicleControl(hand_brake=True))
                queue_id = queue_vehicle.id
            near = list(points[str(spec["fork"])])
            rng.shuffle(near)
            actors = []
            for route in near:
                if len(route) < 50:
                    continue
                loc = pose(route[0])
                if any(loc.location.distance(pose(r[0]).location) < 9 for r, _ in actors):
                    continue
                obj = spawn(
                    rng.choice(
                        [
                            "vehicle.audi.a2",
                            "vehicle.tesla.model3",
                            "vehicle.nissan.patrol",
                            "vehicle.lincoln.mkz_2020",
                        ]
                    ),
                    loc,
                )
                if obj:
                    others.append(obj)
                    actors.append((np.array(route), rng.uniform(5.5, 10.5)))
                if len(others) >= spec["traffic"]:
                    break
            lead = None
            if spec.get("lead"):
                lead = spawn("vehicle.audi.a2", pose(road[17]))
                if lead:
                    others.append(lead)
                    actors.append((road[17::2], 6.5))
            cross = road[N - 14]
            side = unit(cross[3] + 90)
            for j in range(spec["walkers"]):
                sign = (-1) ** j
                pt = (
                    cross[:2]
                    + sign * side * (2.6 + 0.55 * (j // 2))
                    + unit(cross[3]) * (j - 2) * 0.85
                )
                human = spawn("walker.pedestrian.0001", pose([*pt, cross[2], 0], 1.35))
                if human:
                    walkers.append((human, sign))
            for _ in range(20):
                w.tick(30)
            print("spawned", len(others), len(walkers), car.get_location(), flush=True)
            startpos = {o.id: xy(o.get_location()) for o in others + [h for h, _ in walkers]}
            moved = Counter()
            closure = late = blocker = None
            crossed = None
            blocked_at = None
            sent = set()
            reasons = Counter()
            max_dev = 0.0
            line_signal = None
            abort_at = None
            brake_at = None
            st0 = -1
            red_since = None
            for tick in range(round((spec.get("drop_by", 78) + 3) / DT)):
                t = round(tick * DT, 3)
                tr = car.get_transform()
                pos = xy(tr.location)
                speed = car.get_velocity().length()
                returning = p.state in ("REJOIN_WAIT", "REJOIN")
                route = (
                    p.return_path if returning and p.return_path is not None else paths[p.target]
                )
                i, st = project(route, pos)
                error = float(np.linalg.norm(pos - route[i, :2]))
                max_dev = max(max_dev, error)
                if crossed is None and st >= N - 49:
                    crossed = t
                pedestrian = None
                for j, (h, sign) in enumerate(walkers):
                    if not h.is_alive:
                        continue
                    if crossed is not None and t >= crossed + j * 0.45:
                        direct = -sign * side
                        h.apply_control(
                            carla.WalkerControl(
                                direction=carla.Vector3D(float(direct[0]), float(direct[1]), 0.0),
                                speed=1.5 if t < crossed + j * 0.45 + 6 else 0.0,
                            )
                        )
                        foot = xy(h.get_location())
                        moved[h.id] = max(moved[h.id], np.linalg.norm(foot - startpos[h.id]))
                        lateral = float((foot - cross[:2]) @ side)
                        side_speed = float(xy(h.get_velocity()) @ side)
                        if st < N - 10 and crossing_occupied(
                            lateral,
                            side_speed,
                            cross[7],
                            max(h.bounding_box.extent.x, h.bounding_box.extent.y),
                            max(0, N - 14 - st) / max(speed, 1),
                        ):
                            pedestrian = max(0, N - 14 - st)
                if t >= spec["closure"] and closure is None:
                    closure = spawn("vehicle.nissan.patrol", pose(road[-1]))
                    if closure:
                        closure.apply_control(carla.VehicleControl(hand_brake=True))
                    p.closed.add("main")
                if spec.get("lost") and t >= spec["closure"] + 2 and late is None:
                    late = spawn("vehicle.audi.a2", pose(paths["east"][-1]))
                    if late:
                        late.apply_control(carla.VehicleControl(hand_brake=True))
                    p.closed.add("east")
                if spec.get("obstruct") and st > N + 8 and blocked_at is None:
                    blocker = spawn("vehicle.nissan.patrol", pose(route[N + 39]))
                    if blocker:
                        blocker_id = blocker.id
                        blocker.apply_control(carla.VehicleControl(hand_brake=True))
                    blocked_at = t
                if blocker and t - blocked_at >= 10:
                    owned.remove(blocker)
                    blocker.destroy()
                    blocker = None
                p.index = i
                p.station = st
                p.ego.x = st
                p.ego.velocity = speed
                p.now = p.pm.simulation_time = t
                p.live_limit = min(spec["speed"], car.get_speed_limit() or 40) / 3.6
                outage = spec.get("outage") and 7.5 <= t < 8.4
                p.scene = sim.Scene(
                    t - 1 if outage else t, pedestrian_m=pedestrian, passing_forbidden=True
                )
                if spec.get("flow") and p.near_committed and not stream and st >= switch + 3 + 8.25:
                    # Stage the platoon before the cancellation. From this point
                    # all vehicles use the regular background controller.
                    for offset, cruise in spec["flow"]:
                        row = road[i - offset]
                        obj = spawn("vehicle.audi.a2", pose(row, 0.3))
                        if not obj:
                            raise RuntimeError("Could not spawn passing traffic")
                        vx, vy = unit(row[3]) * cruise
                        obj.set_target_velocity(carla.Vector3D(x=float(vx), y=float(vy), z=0.0))
                        startpos[obj.id] = row[:2]
                        stream.append(obj)
                        others.append(obj)
                        actors.append((road, cruise))
                elif stream:
                    stream_samples.append(
                        [
                            t,
                            [
                                [
                                    o.id,
                                    *xy(o.get_location()),
                                    *xy(o.get_velocity()),
                                    o.get_transform().rotation.yaw,
                                ]
                                for o in stream
                            ],
                        ]
                    )
                if incident and p.near_committed and event is None:
                    progress = (st - (switch + 3)) / (BAY_END - BAY_START)
                    if progress >= spec["fraction"]:
                        event = dict(
                            kind=incident, time=t, progress=progress, station=st, speed=speed
                        )
                        if incident in ("change", "merge", "flow"):
                            if not p.submit(
                                "Вернись в полосу, едем к прежнему входу",
                                message_id="change",
                                version=p.trip.version,
                            ):
                                raise RuntimeError("Return request rejected")
                        if incident in ("merge", "vehicle", "pedestrian"):
                            row = road[i + 7].copy()
                            if incident != "merge":
                                row[:2] += unit(row[3] + 90) * (
                                    4.3 if incident == "pedestrian" else 2.75
                                )
                            human = incident == "pedestrian"
                            hazard = spawn(
                                "walker.pedestrian.0001" if human else "vehicle.audi.a2",
                                pose(row, 1.15 if human else 0.35),
                            )
                            if not hazard:
                                raise RuntimeError("Could not stage interruption")
                            event.update(actor=hazard.id, initial=row[:2].tolist(), index=i + 7)
                            if not human:
                                hazard.apply_control(carla.VehicleControl(hand_brake=True))
                        print("incident", event, flush=True)
                if hazard:
                    age = t - event["time"]
                    if age > 0:
                        hazard_samples.append(
                            [t, *xy(hazard.get_location()), hazard.get_velocity().length()]
                        )
                    if incident == "pedestrian":
                        direct = -unit(road[event["index"], 3] + 90)
                        hazard.apply_control(
                            carla.WalkerControl(
                                direction=carla.Vector3D(*map(float, direct), 0.0), speed=1.5
                            )
                        )
                        if age > 0.4:
                            event["walked"] = float(
                                np.linalg.norm(xy(hazard.get_location()) - event["initial"])
                            )
                    if age >= (7 if incident == "pedestrian" else 5):
                        owned.remove(hazard)
                        hazard.destroy()
                        hazard = None
                        event["removed"] = t
                if p.offer and p.offer["id"] not in sent and spec["reply"] is not None:
                    k = p.offer["id"]
                    diversion = p.offer.get("diversion")
                    # Original passengers have no scripted consent to new requests.
                    answer = (
                        spec.get("diversion_reply")
                        if diversion
                        else spec["reply"]
                        if k == 1
                        else "третий вход"
                    )
                    if (
                        answer is not None
                        and t
                        >= p.offer.get("issued", p.offer["expires"] - p.window)
                        + (spec["delay"] if k == 1 else 1)
                        - 1e-6
                    ):
                        p.submit(
                            answer,
                            message_id=f"r{k}",
                            version=p.trip.version,
                            offer_id=k,
                        )
                        sent.add(k)
                if spec.get("abort") and st >= N + 6 and abort_at is None:
                    p.submit("Стой", message_id="stop", version=p.trip.version)
                    abort_at = t
                at_light = car.is_at_traffic_light()
                p.crossing_green = at_light and str(car.get_traffic_light_state()) == "Green"
                red = at_light and str(car.get_traffic_light_state()) in ("Red", "Yellow")
                if st0 < N <= st:
                    line_signal = str(car.get_traffic_light_state()) if at_light else "no_trigger"
                st0 = st
                if queue_vehicle and t >= spec["clear_at"]:
                    owned.remove(queue_vehicle)
                    queue_vehicle.destroy()
                    queue_vehicle = None
                traffic = [o for o in others if o.is_alive]
                for o in traffic:
                    moved[o.id] = max(
                        moved[o.id], np.linalg.norm(xy(o.get_location()) - startpos[o.id])
                    )
                ids = []
                boxes, p.queue_count = observations(
                    car,
                    traffic + staged + [a for a in (blocker, queue_vehicle, hazard) if a],
                    shapes,
                    route,
                    i,
                    radius=100 if bay is not None else 62,
                    ids=ids,
                )
                occupied = blocked = ()
                if not outage and (N - (65 if bay is not None else 34)) <= st < N:
                    occupied, blocked = exits.update(t, boxes)
                    p.scene = sim.Scene(
                        t,
                        pedestrian_m=pedestrian,
                        passing_forbidden=True,
                        occupied_exits=occupied,
                        blocked_exits=blocked,
                    )
                if not exit_changes or exit_changes[-1][2:] != (occupied, blocked):
                    exit_changes.append((t, st, occupied, blocked))
                light = car.get_traffic_light() if red else None
                p.signal_wait = 0
                if not red or st >= N:
                    red_since = None
                elif red_since is None:
                    red_since = t
                if light:
                    duration = (
                        light.get_red_time()
                        if str(light.get_state()) == "Red"
                        else light.get_yellow_time() + light.get_red_time()
                    )
                    p.signal_wait = max(0, duration - light.get_elapsed_time())
                if red_since is not None and spec.get("signal_history"):
                    p.signal_wait = residual_wait(
                        spec["signal_history"], t - red_since, p.signal_wait
                    )
                if cycles:
                    frame = observe()
                    if red_since is not None and light:
                        prediction = next_green(cycles.get(light.id, []), frame, DT)
                        if tick % 4 == 0:
                            phase_samples.append([t, light.id, frame, p.signal_wait, prediction])
                        if prediction is not None:
                            p.signal_wait = prediction
                reserve_bay = False
                if bay is not None and (p.near_committed or N - 65 <= st <= switch):
                    yaw = math.radians(tr.rotation.yaw)
                    bay_boxes = boxes + parked
                    for h, _ in walkers:
                        if h.is_alive:
                            bay_boxes.append(
                                [*xy(h.get_location()), 0, 0.4, 0.4, *xy(h.get_velocity())]
                            )
                    gap_to_bay = path_clearance(
                        pos, yaw, speed, control_paths["bay"][i:], ego_box, bay_boxes
                    )
                    clear = math.isinf(gap_to_bay)
                    # An actor can enter the lane after the initial map survey.
                    # Never change the location behind the passenger's back.
                    if (
                        not clear
                        and not outage
                        and p.state == "TO_DROP"
                        and not (p.offer or p.near_committed or p.near_declined)
                    ):
                        alternate = reachable_bay(
                            ((s, pair[1]) for s, pair in bay_paths.items() if s != switch),
                            st,
                            i,
                            pos,
                            yaw,
                            speed,
                            ego_box,
                            bay_boxes,
                        )
                        if alternate is not None:
                            bay_changes.append(
                                dict(
                                    time=t,
                                    station=st,
                                    previous=switch,
                                    selected=alternate,
                                    conflict_m=gap_to_bay,
                                )
                            )
                            switch = alternate
                            bay, control_paths["bay"] = bay_paths[switch]
                            paths["bay"] = bay
                            p.routes["bay"] = (bay, None)
                            clear = True
                    if tick % 4 == 0:
                        bay_samples.append(
                            dict(
                                time=t,
                                station=st,
                                clear=clear,
                                conflict_m=None if clear else gap_to_bay,
                                speed=speed,
                                limit=p.live_limit,
                                light=str(signal.get_state()) if signal else None,
                                committed=p.near_committed,
                                switch=switch,
                            )
                        )
                    p.bay_ready = clear and inside_bay(bay, pos, yaw, ego_box)
                    # Preserve the fork while a newly stationary vehicle is
                    # being confirmed, including the first tick after a yield.
                    open_routes = set(paths) - {"bay"} - p.closed
                    reserve_bay = (
                        clear
                        and not p.near_declined
                        and not p.near_committed
                        and not (open_routes - set(occupied))
                    )
                    if not p.near_committed and p.state == "TO_DROP" and clear and not outage:
                        reason = None
                        if not (open_routes - set(blocked)):
                            reason = "all_exits_blocked"
                        elif cycles and signal and str(signal.get_state()) in ("Red", "Yellow"):
                            delay = next_green(cycles.get(signal.id, []), frame, DT)
                            if delay is not None:
                                eta = remaining_time(
                                    st,
                                    len(route) - 1,
                                    N,
                                    p.live_limit,
                                    speed,
                                    p.target != "main",
                                    delay,
                                    p.queue_count,
                                )[0]
                                if tick % 4 == 0:
                                    phase_samples.append([t, signal.id, frame, None, delay])
                                if t + eta > p.trip.drop_by:
                                    reason = "signal_delay"
                        if reason:
                            p.scene = replace(
                                p.scene,
                                near_stop=sim.NearStop(
                                    "bay", switch, round(p.forecast("bay")[0], 2), reason
                                ),
                            )
                if p.near_committed:
                    # Reserve the first five metres of the parking lane beyond
                    # the stop for egress. A late arrival can obstruct this
                    # area without intersecting the car's current footprint.
                    end = len(bay) - 1
                    extension = road[end + 1 : end + 1 + spec.get("egress", 0)].copy()
                    extension[:, :2] += bay[-1, :2] - road[end, :2]
                    approach = np.vstack((control_paths["bay"], extension))
                    if p.state == "TO_DROP":
                        blocked_entry = math.isfinite(
                            path_clearance(pos, yaw, speed, approach[i:], ego_box, bay_boxes)
                        )
                        if blocked_entry:
                            p.scene = replace(p.scene, pull_in_blocked=True)
                            p.bay_ready = False
                    feet = [xy(h.get_location()) for h, _ in walkers if h.is_alive]
                    if hazard and hazard.type_id.startswith("walker."):
                        feet.append(xy(hazard.get_location()))
                    for foot in feet:
                        j, fs = project(road, foot)
                        across = (foot - road[j, :2]) @ unit(road[j, 3] + 90)
                        if st - 1 <= fs <= min(st + 10, end + 7) and -2.0 <= across <= 5.0:
                            p.scene = replace(
                                p.scene, pedestrian_m=float(np.linalg.norm(foot - pos))
                            )
                            p.bay_ready = False
                            break
                    p.return_context = (road, pos, yaw, ego_box, bay[-1, 7], bay_boxes)
                p.clear_of_turn = (
                    spec.get("release_on_straight", False)
                    and N < st < N + 27
                    and cleared_turn(route, i, pos, math.radians(tr.rotation.yaw), ego_box)
                )
                p.replan()
                if reserve_bay and not p.near_committed and p.state == "TO_DROP":
                    p.cap = 0
                if p.near_committed:
                    boxes = bay_boxes
                route = paths[p.target]
                if tick % 4 == 0:
                    eta, minimum = p.forecast(p.target)
                    eta_samples.append([t, p.target, eta, minimum, p.queue_count, p.signal_wait])
                    risk = t + eta > p.trip.drop_by
                    if risk and not p.eta_risk and not p.dropped:
                        p.emit(
                            "DEADLINE_RISK",
                            "estimated_delay",
                            eta=eta,
                            queued=p.queue_count,
                            signal_wait=p.signal_wait,
                        )
                    p.eta_risk = risk
                    if lead:
                        if brake_at is None and st >= 30:
                            brake_at = t
                        actors[-1] = (
                            actors[-1][0],
                            0 if brake_at is not None and t - brake_at < 4 else 6.5,
                        )
                    # Include the staged queue in background obstacle checks.
                    stationary = staged + [a for a in (queue_vehicle, hazard) if a]
                    background(car, others, actors, walkers, stationary)
                guard = p.target in occupied and st < N
                if guard:
                    room = max(0, p.site.fork - st - 0.6)
                    p.cap = min(p.cap, math.sqrt(4.0 * room), room * 0.95)
                steering = (
                    p.return_path
                    if p.state in ("REJOIN_WAIT", "REJOIN") and p.return_path is not None
                    else control_paths[p.target]
                )
                conflicts = []
                ctrl, target, why, gap = control(
                    car,
                    steering,
                    i,
                    p.cap,
                    boxes,
                    red and st < N,
                    ego_box,
                    spec.get("rear_offset", 1.2),
                    conflicts=conflicts,
                    resumed=p.returned_at is not None
                    or (p.launch_profile == "accelerate" and p.state == "REJOIN"),
                )
                if "vehicle" in why:
                    for k, source in conflicts:
                        constraint_samples.append(
                            [t, ids[k] if k < len(ids) else None, source, boxes[k]]
                        )
                if guard:
                    why.append("exit")
                if p.clear_of_turn:
                    why.append("straight")
                if p.scene.pedestrian_m is not None:
                    why.append("pedestrian")
                if p.scene.pull_in_blocked:
                    why.append("pull_in_blocked")
                if p.state in ("REJOIN_WAIT", "REJOIN"):
                    why.append(p.state)
                if outage:
                    why.append("stale")
                reasons.update(set(why))
                car.apply_control(ctrl)
                while not contacts.empty():
                    hits.append(contacts.get_nowait())
                rows.append(
                    [
                        t,
                        *pos,
                        speed,
                        p.state,
                        p.target,
                        st,
                        error,
                        target,
                        why,
                        tr.rotation.yaw,
                        int(at_light),
                        str(car.get_traffic_light_state()),
                        gap if math.isfinite(gap) else None,
                    ]
                )
                if tick % 4 == 0:
                    samples.append(
                        [
                            t,
                            [
                                [o.id, round(o.get_location().x, 2), round(o.get_location().y, 2)]
                                for o in traffic
                            ],
                            [
                                [h.id, round(h.get_location().x, 2), round(h.get_location().y, 2)]
                                for h, _ in walkers
                                if h.is_alive
                            ],
                        ]
                    )
                if tick % 250 == 0:
                    print(t, p.state, p.target, round(st, 1), round(speed, 2), why, flush=True)
                if (
                    hits
                    or error > 3
                    or (p.state in ("COMPLETE", "ASSISTANCE", "CANCELLED") and speed < 0.05)
                ):
                    break
                w.tick(30)
            sim.Journal.replay(p.log.events)
            stats = dict(
                map=m.name,
                case=spec["case"],
                state=p.state,
                entrance=p.target,
                t=t,
                station=st,
                peak_kmh=max(x[3] for x in rows) * 3.6,
                max_error=max_dev,
                contacts=hits,
                walkers_moved=sum(bool(moved[o.id] > 1) for o, _ in walkers),
                moving=sum(bool(moved[o.id] > 3) for o in others),
                traffic=len(others),
                signal=line_signal,
                stop_reasons=dict(reasons),
                physical_closure=bool(closure),
                second_closure=bool(late),
                blocked_at=blocked_at,
                blocker_id=blocker_id,
                queue_vehicle_id=queue_id,
                lead_id=lead.id if lead else None,
                brake_at=brake_at,
                abort_at=abort_at,
                walkers=len(walkers),
                fork=spec["fork"],
                dropped=p.dropped,
                bay_available=bay is not None,
                bay_checks=checks,
                parked_actor_ids=[a.id for a in staged],
                bay_switch=switch if bay is not None else None,
                bay_verified=p.bay_ready if p.near_committed else False,
                interruption=event,
                returned_at=p.returned_at,
                aligned_green=phase_start,
                wall=time.monotonic() - start,
            )
            with gzip.open(save / "trace.json.gz", "xt") as f:
                json.dump(
                    dict(
                        stats=stats,
                        rows=rows,
                        samples=samples,
                        bay_samples=bay_samples,
                        parked_boxes=parked,
                        staged_boxes=staged_boxes,
                        bay_changes=bay_changes,
                        return_path=p.return_path.tolist() if p.return_path is not None else None,
                        hazard_samples=hazard_samples,
                        flow_samples=stream_samples,
                        constraint_samples=constraint_samples,
                        gap_checks=p.gap_checks,
                        in_motion=p.in_motion,
                        launch_profile=p.launch_profile,
                        ego_box=ego_box,
                        eta_samples=eta_samples,
                        green_starts=cycles,
                        phase_samples=phase_samples,
                        exit_changes=exit_changes,
                        events=p.log.events,
                        paths={k: v.tolist() for k, v in paths.items()},
                    ),
                    f,
                    ensure_ascii=False,
                )
            return stats
        finally:
            p.close()
            for o in owned:
                if o.type_id.startswith("sensor.") and o.is_alive:
                    o.stop()
            client.apply_batch_sync(
                [carla.command.DestroyActor(a.id) for a in reversed(owned)], True
            )
            for _ in range(5):
                w.tick(30)

    def cases(town):
        for i, (case, delay, reply) in enumerate(
            [
                ("right", 3, "второй вход"),
                ("left", 5, "третий вход"),
                ("lost", 4, "второй вход"),
                ("outage", 2, "третий вход"),
                ("obstruct", 3, "второй вход"),
                ("silent", 0, None),
            ]
        ):
            yield dict(
                case=case,
                mode="preserve",
                seed=3201 + i,
                reply=reply,
                delay=delay,
                traffic=26,
                walkers=5,
                closure=6,
                speed=50,
                outage=case == "outage",
                obstruct=case == "obstruct",
                lost=case == "lost",
                fork=[0, 0, 5, 5, 9, 9][i],
            )

        for i, (name, fork, delay) in enumerate(
            [
                ("cascade", 6, 4),
                ("interrupt", 7, 2),
                ("braking", 118 if town == "Town12" else 122, 3),
                ("deadline", 7, 9.9),
            ]
        ):
            yield dict(
                case=name,
                mode="preserve",
                seed=4260 + i,
                reply="второй вход",
                delay=delay,
                traffic=40,
                walkers=9,
                closure=6,
                speed=60,
                outage=name in ("cascade", "deadline"),
                obstruct=name == "cascade",
                lost=name in ("cascade", "deadline"),
                fork=fork,
                abort=name == "interrupt",
                lead=name in ("braking", "cascade"),
            )

    def interruption_cases(town):
        base = next(s for s in cases(town) if s["case"] == "lost")
        for percent in (10, 30, 60, 90):
            for kind in ("change", "merge", "vehicle", "pedestrian"):
                yield dict(
                    base,
                    case=f"{kind}_{percent}",
                    fraction=percent / 100,
                    first_shift=10,
                    egress=5,
                    incident=kind,
                    diversion_reply="да",
                    observe_signals=True,
                    align_green=True,
                    near_stop=True,
                )

    def flow_cases(town, *, rolling=False):
        base = next(s for s in interruption_cases(town) if s["case"] == "change_90")
        if rolling:
            base["rolling"] = True
        for label, speed, offsets in (
            ("slow", 3.0, [15, 25, 76, 86]),
            ("closing", 5.2, [34, 96, 105]),
            ("medium", 4.7, [12, 21, 79, 89]),
            ("fast", 5.0, [19, 30, 96, 105]),
            ("short", 3.8, [16, 27, 45, 56, 67, 78, 89, 100]),
        ):
            yield dict(base, case=label, incident="flow", flow=[(d, speed) for d in offsets])
        if rolling:
            for label, offsets in (("queued", [6, 96, 105]), ("convoy", range(6, 105, 10))):
                speed = 5.2 if label == "queued" else 3.8
                yield dict(base, case=label, incident="flow", flow=[(d, speed) for d in offsets])

    def queue_cases(town):
        """Same branch, initial request and blockage, three passenger policies."""
        base = next(s for s in cases(town) if s["case"] == "obstruct")
        for name, reply in (("accept", "да"), ("decline", "нет"), ("wait", None)):
            yield dict(
                base,
                case="queue_" + name,
                reply="третий вход",
                obstruct=False,
                queue_exit="central",
                clear_at=38.0,
                diversion_reply=reply,
            )

    def blocked_cases(town):
        """Two entrances closed and the only other outbound lane occupied."""
        base = next(s for s in cases(town) if s["case"] == "deadline")
        for name, reply in (("accept", "да"), ("decline", "нет"), ("wait", None)):
            yield dict(
                base,
                case="blocked_" + name,
                queue_exit="central",
                clear_at=85.0,
                diversion_reply=reply,
            )

    def main():
        parser = argparse.ArgumentParser()
        parser.add_argument("town", choices=["Town12", "Town13"])
        parser.add_argument("root", type=Path)
        parser.add_argument("output")
        parser.add_argument("--cases", nargs="+")
        parser.add_argument(
            "--park-after-survey",
            action="store_true",
            help="Place the parked cars after initial path selection, before starting the trip.",
        )
        parser.add_argument(
            "--parked-cars",
            type=int,
            choices=range(5),
            default=0,
            help="Stage up to four parked cars 6 m apart in the pull-in lane.",
        )
        parser.add_argument(
            "--release-on-straight",
            action="store_true",
            help="Use measured junction clearance and tracking alignment to end the turn speed cap.",
        )
        parser.add_argument(
            "--near-stop",
            action="store_true",
            help="Enable simulated, passenger-approved drop-off in mapped parking lanes before a junction. Uses 100 m vector observations.",
        )
        suites = parser.add_mutually_exclusive_group()
        suites.add_argument(
            "--moving-gaps",
            action="store_true",
            help="Rejoin moving traffic after cancelling a late pull-in.",
        )
        suites.add_argument(
            "--interruptions",
            action="store_true",
            help="Interrupt a passenger-approved pull-in at four progress levels.",
        )
        suites.add_argument(
            "--blocked-approach",
            action="store_true",
            help="Two closed entrances and a stopped vehicle blocking the remaining branch.",
        )
        suites.add_argument(
            "--exit-queue",
            action="store_true",
            help="Run three additional consent scenarios with a stopped car.",
        )
        parser.add_argument(
            "--diversion-reply",
            choices=("accept", "decline"),
            help="Separate passenger experiment. Default is no consent to additional offers.",
        )
        parser.add_argument(
            "--observe-signals",
            action="store_true",
            help="Measure local periodic green phases before spawning traffic",
        )
        parser.add_argument(
            "--align-green",
            action="store_true",
            help="Wait for the approach green transition before spawning actors. Includes signal observations.",
        )
        parser.add_argument(
            "--signal-history",
            type=Path,
            help="Prior signal waits (JSON pairs of duration in seconds and release observed)",
        )
        parser.add_argument(
            "--rear-reference",
            dest="rear_offset",
            action="store_const",
            const=1.2,
            default=argparse.SUPPRESS,
            help=argparse.SUPPRESS,
        )
        parser.add_argument(
            "--rear-offset",
            type=float,
            choices=(0.0, 1.2),
            default=1.2,
        )
        parser.add_argument(
            "--drop-by",
            type=int,
            choices=(78, 135),
            default=78,
            help="Simulated seconds to complete drop-off. Use 135 for coverage reruns.",
        )
        parser.add_argument(
            "--rolling", action="store_true", help="Test a measured-speed launch in moving traffic."
        )
        args = parser.parse_args()
        if args.rolling and not args.moving_gaps:
            parser.error("--rolling requires --moving-gaps")
        if args.interruptions or args.moving_gaps:
            if args.parked_cars or args.diversion_reply or args.drop_by != 78:
                parser.error("Interruption cases define their own staging, replies and deadline")
            args.near_stop = args.align_green = True
        if args.parked_cars and not args.near_stop:
            parser.error("--parked-cars requires --near-stop")
        if args.park_after_survey and not args.parked_cars:
            parser.error("--park-after-survey requires --parked-cars")
        out = args.root / args.output
        out.mkdir(exist_ok=False)
        if (args.exit_queue or args.blocked_approach) and args.diversion_reply:
            parser.error("The exit queue suite defines its own passenger responses")
        suite = (
            blocked_cases if args.blocked_approach else queue_cases if args.exit_queue else cases
        )
        if args.interruptions:
            suite = interruption_cases
        scenarios = (
            flow_cases(args.town, rolling=args.rolling) if args.moving_gaps else suite(args.town)
        )
        jobs = [s for s in scenarios if not args.cases or s["case"] in args.cases]
        if args.diversion_reply:
            for job in jobs:
                job["diversion_reply"] = "да" if args.diversion_reply == "accept" else "нет"
        if args.observe_signals or args.align_green:
            for job in jobs:
                job["observe_signals"] = True
                job["align_green"] = args.align_green
        if args.signal_history:
            history = json.loads(args.signal_history.read_text())
            if not history or not all(
                isinstance(duration, (int, float))
                and math.isfinite(duration)
                and duration > 0
                and isinstance(done, bool)
                for duration, done in history
            ):
                parser.error("Expected positive durations and boolean release flags.")
            for job in jobs:
                job["signal_history"] = history
        if args.drop_by != 78:
            for job in jobs:
                job["drop_by"] = args.drop_by
        for job in jobs:
            job["rear_offset"] = args.rear_offset
            if args.near_stop:
                job["near_stop"] = True
            if args.parked_cars:
                job["parked_cars"] = args.parked_cars
                job["park_after_survey"] = args.park_after_survey
            if args.release_on_straight:
                job["release_on_straight"] = True
        assert jobs
        (out / "protocol.json").write_text(json.dumps(jobs, indent=2, ensure_ascii=False))
        maps = json.loads((args.root / (args.town + ".json")).read_text())
        client = carla.Client("127.0.0.1", 2450)
        client.set_timeout(60)
        w = client.get_world()
        m = SimpleNamespace(name=args.town)
        if args.near_stop:
            m.geometry = w.get_map()
        assert "READY " + args.town + " " in (args.root / (args.town + "-server.log")).read_text()
        assert w.get_settings().synchronous_mode
        print("connected", m.name, flush=True)
        points = json.loads((args.root / (args.town + "-traffic.json")).read_text())
        for spec in jobs:
            save = out / spec["case"]
            save.mkdir()
            try:
                report = trial(client, w, m, points, spec, street(maps[spec["fork"]]), save)
            except Exception:
                traceback.print_exc()
                raise
            print("RESULT", report, flush=True)
            (save / "result.json").write_text(json.dumps(report, indent=2))

    if __name__ == "__main__":
        main()
