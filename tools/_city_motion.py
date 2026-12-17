"""Geometry and arrival estimates for the CARLA passenger test driver."""

import math

import numpy as np


def steering_path(path):
    """Compensate for the front corner sweeping outside the rear tracking arc."""
    curve = np.array(path, dtype=float, copy=True)
    if len(curve) < 3:
        return curve
    yaw = np.unwrap(np.deg2rad(curve[:, 3]))
    spacing = np.maximum(0.1, np.linalg.norm(np.gradient(curve[:, :2], axis=0), axis=1))
    bend = np.gradient(yaw) / spacing
    smooth = np.convolve(np.pad(bend, 3, mode="edge"), np.ones(7) / 7, mode="valid")
    reserve = np.clip(curve[:, 7] / 2 - 1.12, 0, 0.22)
    offset = np.clip(1.7 * smooth, -reserve, reserve)
    # At a tight exit the pursuit target is already on the straight while
    # the front corner is still turning. Carry the bias for one lookahead,
    # then taper it out. Do not propagate across a reversal of curvature.
    distance = np.r_[0, np.cumsum(np.linalg.norm(np.diff(curve[:, :2], axis=0), axis=1))]
    for i in np.flatnonzero(np.abs(bend) > 1 / 7):
        j = np.searchsorted(distance, distance[i] + 8)
        for k in range(i + 1, j):
            if bend[k] * bend[i] < -0.001:
                break
            gain = min(1.0, (8 - (distance[k] - distance[i])) / 4)
            extra = min(abs(offset[i]) * gain, reserve[k])
            if extra > abs(offset[k]):
                offset[k] = math.copysign(extra, bend[i])
    curve[:, 0] -= offset * np.sin(yaw)
    curve[:, 1] += offset * np.cos(yaw)
    curve[:, 3] = np.rad2deg(np.arctan2(np.gradient(curve[:, 1]), np.gradient(curve[:, 0])))
    return curve


def first_overlap(poses, extent, boxes, margin=0.25, *, actors=None):
    """First conflict along XY/yaw samples, using four separating axes.

    poses contains centres and headings in radians. boxes contains centres,
    headings and half dimensions, one box per actor or per actor and pose.
    """
    if not len(boxes):
        return None
    x, y, yaw = np.asarray(poses).T[:, None, :]
    other = np.asarray(boxes)
    if other.ndim == 2:
        other = other[:, None, :]
    a, b, angle, half_length, half_width = np.moveaxis(other, -1, 0)
    dx, dy = a - x, b - y
    c, s = np.abs(np.cos(angle - yaw)), np.abs(np.sin(angle - yaw))
    length, width = extent
    ct, st = np.cos(yaw), np.sin(yaw)
    ca, sa = np.cos(angle), np.sin(angle)
    hit = (
        (np.abs(dx * ct + dy * st) <= length + half_length * c + half_width * s + margin)
        & (np.abs(dy * ct - dx * st) <= width + half_length * s + half_width * c + margin)
        & (np.abs(dx * ca + dy * sa) <= half_length + length * c + width * s + margin)
        & (np.abs(dy * ca - dx * sa) <= half_width + length * s + width * c + margin)
    )
    indices = np.flatnonzero(hit.any(axis=0))
    if actors is not None and len(indices):
        actors.extend(np.flatnonzero(hit[:, indices[0]]).tolist())
    return int(indices[0]) if len(indices) else None


def path_clearance(position, yaw, speed, path, ego_box, obstacles, *, conflicts=None):
    """Distance to a predicted conflict, including the current tracking error.

    Obstacles are [x, y, yaw, half_length, half_width, vx, vy]. Predict
    translation for up to two seconds. Preserve the current boxes as well.
    """
    if not obstacles or not len(path):
        return math.inf
    route = path[:48]
    angles = np.unwrap(np.deg2rad(route[:, 3]))
    delta = (yaw - angles[0] + math.pi) % (2 * math.pi) - math.pi
    lengths = np.r_[0, np.cumsum(np.linalg.norm(np.diff(route[:, :2], axis=0), axis=1))]
    ds = np.arange(0, lengths[-1] + 0.01, 0.4)
    blend = np.maximum(0.0, 1 - ds / 5)
    heading = np.interp(ds, lengths, angles) + delta * blend
    pos = np.column_stack([np.interp(ds, lengths, axis) for axis in route[:, :2].T])
    pos += blend[:, None] * (position - route[0, :2])
    ox, oy, angle, hl, hw = ego_box
    pos[:, 0] += ox * np.cos(heading) - oy * np.sin(heading)
    pos[:, 1] += ox * np.sin(heading) + oy * np.cos(heading)
    poses = np.column_stack([pos, heading + angle])
    traffic = np.asarray(obstacles, dtype=float)
    eta = np.minimum(2, ds / max(2, speed))
    boxes = np.repeat(traffic[:, None, :5], len(ds), axis=1)
    boxes[:, :, :2] += traffic[:, None, 5:] * eta[None, :, None]
    best = math.inf
    for source, b in (("current", traffic[:, :5]), ("predicted", boxes)):
        actors = [] if conflicts is not None else None
        hit = first_overlap(poses, (hl, hw), b, actors=actors)
        if hit is not None and ds[hit] < best:
            best = float(ds[hit])
            if conflicts is not None:
                conflicts[:] = [(j, source) for j in actors]
    return best


class ExitProfile:
    """Speed envelope for an accepted route after a verified return to traffic."""

    def __init__(self, path):
        if len(path) < 2 or not np.isfinite(path[:, [0, 1, 3]]).all():
            raise ValueError("Expected a finite route with at least two samples")
        self.ds = np.linalg.norm(np.diff(path[:, :2], axis=0), axis=1)
        self.arc = np.r_[0, np.cumsum(self.ds)]
        yaw = np.unwrap(np.deg2rad(path[:, 3]))
        turn = np.abs(np.diff(yaw)) / np.maximum(0.01, self.ds)
        # Limit both ends of each segment, including the wrap through +/- pi.
        curvature = np.maximum(np.r_[turn, 0], np.r_[0, turn])
        # Carry the bend speed through the exit while the rear is still turning.
        curve = np.flatnonzero(curvature > 0.01)
        self.exit = int(curve[-1]) if len(curve) else None
        squared = 3.6 / np.maximum(1e-6, curvature)
        if self.exit is not None:
            end = np.searchsorted(self.arc, self.arc[self.exit] + 3.0)
            squared[self.exit : end] = np.minimum(squared[self.exit : end], squared[self.exit])
        # Allow 2.5 m/s² for slowing into the next bend.
        braking = squared + 5 * self.arc
        self.speed = np.sqrt(
            np.maximum(0, np.minimum.accumulate(braking[::-1])[::-1] - 5 * self.arc)
        )

    def cap(self, station, *, cleared=True):
        if not cleared and self.exit is not None and station > self.exit:
            station = self.exit
        return float(np.interp(station, np.arange(len(self.arc)), self.speed))

    def forecast(self, station, limit, speed, wait, queue, fork, *, ceiling=None):
        if limit <= 0:
            return math.inf, math.inf
        start = np.interp(station, np.arange(len(self.arc)), self.arc)
        metres = np.maximum(0, self.arc[1:] - np.maximum(start, self.arc[:-1]))
        caps = np.minimum(limit, self.speed)
        travel = metres / np.maximum(caps[1:], caps[:-1])
        minimum = float(travel.sum()) + 1
        cruise = min(limit, self.cap(station))
        launch = max(0, cruise - speed) ** 2 / (4 * cruise)
        brake = min(limit / 7, math.sqrt(metres.sum()))
        delay = 0
        if station < fork:
            arrival = travel[: max(0, fork - 5)].sum() + launch
            delay = max(0, wait + 2.2 * queue - arrival)
        estimate = minimum + launch + brake + delay
        if ceiling is not None and ceiling > limit:
            # A live speed sign can change on the next road. For rejecting
            # the contract only, bound future speeds by the mission ceiling.
            optimistic = np.minimum(ceiling, self.speed)
            minimum = float((metres / np.maximum(optimistic[1:], optimistic[:-1])).sum()) + 1
        return estimate, minimum


def following_limit(gap, speed, yaw, boxes, conflicts):
    """Bound speed behind a moving leader without spending its stopping distance."""
    free = max(0, gap - 1.0 - 0.25 * speed)
    static = min(math.sqrt(5 * free), free * 0.92)
    if not conflicts:
        return static
    for k, source in conflicts:
        _, _, angle, _, _, vx, vy = boxes[k]
        ahead = vx * math.cos(yaw) + vy * math.sin(yaw)
        side = vy * math.cos(yaw) - vx * math.sin(yaw)
        if source != "current" or math.cos(angle - yaw) < 0.98 or ahead < 0.5 or abs(side) > 0.45:
            return static
    # Keep the instantaneous-stop envelope. Remove only the low-speed
    # crawl ramp for an aligned leader that has already moved away.
    return min(math.sqrt(5 * free), max(static, (gap - 1.0) / 0.9))


def crossing_occupied(lateral, side_speed, lane_width, pedestrian_radius, approach_s):
    """Occupancy in a lane corridor, including pedestrians walking into it."""
    edge = lane_width / 2 + pedestrian_radius + 0.3
    if abs(lateral) <= edge:
        return True
    if lateral * side_speed >= 0 or abs(side_speed) < 0.1:
        return False
    return (abs(lateral) - edge) / abs(side_speed) <= min(4, max(1.5, approach_s))


def residual_wait(history, waited, phase_remaining):
    """Estimate time to release from earlier red-light episodes.

    A red timer can describe just one phase of a multi-direction junction.
    Integrate the conditional survival curve up to the longest observation.
    A run that ended on red leaves the risk set without counting as a green.
    """
    at_risk = sorted((t, not done) for t, done in history if t > waited)
    survival, last, mean = 1.0, waited, 0.0
    for index, (duration, censored) in enumerate(at_risk):
        mean += survival * (duration - last)
        if not censored:
            survival *= 1 - 1 / (len(at_risk) - index)
        last = duration
    return max(phase_remaining, mean)


def next_green(starts, frame, dt):
    """Seconds until a periodic green, or None if past observations disagree."""
    if len(starts) < 3 or starts[-1] > frame:
        return None
    older, newer = np.diff(starts[-3:])
    if min(older, newer) <= 0 or abs(older - newer) * dt > 0.5:
        return None
    period = (older + newer) / 2
    left = starts[-1] + period - frame
    return float(left * dt) if left > 0 else None


def remaining_time(station, end, fork, limit, speed, turn, signal_wait, queue):
    """Expected travel time and a lower bound, both including drop-off dwell."""
    if limit <= 0:
        return math.inf, math.inf
    approach = max(0, min(fork - 30, end) - station)
    bend = max(0, min(fork + 27, end) - max(fork - 30, station))
    exit_m = max(0, end - max(station, fork + 27))
    curve_limit = min(limit, 4.5 if turn else 8.0)
    minimum = (approach + exit_m) / limit + bend / curve_limit + 1.0
    # Approximate a launch from the current speed and a terminal braking ramp.
    cruise = curve_limit if bend and not approach else limit
    launch = min(max(0, cruise - speed) ** 2 / (2 * 2 * cruise), max(0, end - station) / cruise)
    brake = min(limit / 4, math.sqrt(max(0, end - station)))
    estimate = minimum + launch + brake
    if station < fork and end > fork:
        # The controller stops five samples upstream. A red that outlasts
        # the approach requires a second launch and a slow terminal approach.
        line = max(station, fork - 5)
        travel = approach / limit + max(0, line - max(fork - 30, station)) / curve_limit
        release = signal_wait + queue * 2.2
        if release > travel + launch:
            restart = curve_limit / 4
            # Controller follows a linear velocity ramp in the last 4.8 m.
            settling = math.log(4.8 / 0.65)
            estimate = release + minimum - travel + restart + brake + settling
    return estimate, minimum


def lane_room(path, poses, ego_box):
    """Signed lateral clearance to an interpolated lane tube in a recorded turn.

    The tube follows lane samples in path columns x, y and width (column 7).
    Poses contain x, y and yaw in radians. Only use this on a single branch
    extending past both ends of the measured section.
    """
    ox, oy, angle, length, width = ego_box
    axis = np.array([[math.cos(angle), math.sin(angle)], [-math.sin(angle), math.cos(angle)]])
    corners = np.array([[1, 1], [-1, 1], [-1, -1], [1, -1]]) * [length, width]
    corners = corners @ axis + [ox, oy]
    x, y, yaw = np.asarray(poses).T[:, :, None]
    px = x + np.cos(yaw) * corners[:, 0] - np.sin(yaw) * corners[:, 1]
    py = y + np.sin(yaw) * corners[:, 0] + np.cos(yaw) * corners[:, 1]
    a, b = path[:-1], path[1:]
    direction = b[:, :2] - a[:, :2]
    lengths = np.sum(direction**2, axis=1)
    if not np.any(lengths > 0):
        raise ValueError("Lane needs at least one nonzero segment")
    dx = px[:, :, None] - a[:, 0]
    dy = py[:, :, None] - a[:, 1]
    along = dx * direction[:, 0] + dy * direction[:, 1]
    alpha = np.clip(along / np.maximum(lengths, 1e-12), 0, 1)
    distance = np.hypot(dx - alpha * direction[:, 0], dy - alpha * direction[:, 1])
    distance[:, :, lengths == 0] = np.inf
    segment = distance.argmin(axis=2)
    fraction = np.take_along_axis(alpha, segment[:, :, None], axis=2)[:, :, 0]
    lane_width = a[segment, 7] + fraction * (b[segment, 7] - a[segment, 7])
    return (lane_width / 2 - distance.min(axis=2)).min(axis=1)


class JunctionExits:
    """Occupied turning corridors, up to one car length beyond the junction.

    The route samples include the OpenDRIVE junction flag in column four.
    A stopped car closes the corridor immediately for speed control. A
    persistent obstruction is required before asking to change destination.
    """

    def __init__(self, paths, fork, ego_box):
        ox, oy, angle, hl, hw = ego_box
        self.extent = hl, hw
        self.corridors = {}
        self.since = {}
        self.last_seen = {}
        self.stamp = None
        for key, path in paths.items():
            branch = path[fork:]
            junction = np.flatnonzero(branch[:, 4])
            if not len(junction):
                continue
            end = int(junction[0])
            while end < len(branch) and branch[end, 4]:
                end += 1
            arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(branch[:, :2], axis=0), axis=1))]
            stop = min(arc[-1], arc[min(end, len(arc) - 1)] + 2 * hl + 1)
            ds = np.arange(0, stop + 0.01, 0.4)
            yaw = np.interp(ds, arc, np.unwrap(np.deg2rad(branch[:, 3])))
            x, y = (np.interp(ds, arc, col) for col in branch[:, :2].T)
            self.corridors[key] = np.column_stack(
                (
                    x + ox * np.cos(yaw) - oy * np.sin(yaw),
                    y + ox * np.sin(yaw) + oy * np.cos(yaw),
                    yaw + angle,
                )
            )

    def update(self, stamp, boxes):
        if self.stamp is not None and not 0 <= stamp - self.stamp <= 0.3:
            self.since.clear()
            self.last_seen.clear()
        self.stamp = stamp
        slow = [b[:5] for b in boxes if math.hypot(*b[5:7]) < 1.0]
        for key, poses in self.corridors.items():
            if first_overlap(poses, self.extent, slow) is not None:
                self.since.setdefault(key, stamp)
                self.last_seen[key] = stamp
            elif key in self.since and stamp - self.last_seen[key] >= 0.45:
                del self.since[key]
                del self.last_seen[key]
        return tuple(self.since), tuple(k for k, t in self.since.items() if stamp - t >= 1.5)


def pull_in_path(road, start, end, centers, widths, ego_box):
    """Smooth transition into a surveyed adjacent right-hand parking lane."""
    if not 0 < start < end - 12 < len(road) - 12:
        return None
    base = road[start : end + 1]
    widths = np.asarray(widths)
    centers = np.asarray(centers)
    if centers.shape != base[:, :2].shape or widths.shape != (len(base),):
        return None
    if not np.isfinite(centers).all() or not np.isfinite(widths).all():
        return None
    if np.any(widths < 2 * (ego_box[4] + abs(ego_box[1]) + 0.2)) or np.any(base[:, 4]):
        return None
    heading = np.deg2rad(base[:, 3])
    right = np.column_stack((-np.sin(heading), np.cos(heading)))
    expected = right * ((widths + base[:, 7]) / 2)[:, None]
    if np.any(np.linalg.norm(centers - base[:, :2] - expected, axis=1) > 0.15):
        return None
    path = road[: end + 1].astype(float, copy=True)
    u = np.minimum(1, np.arange(len(base)) / (end - start - 4))
    path[start:, :2] += (centers - base[:, :2]) * (u**2 * (3 - 2 * u))[:, None]
    path[start:, 3] = np.rad2deg(
        np.arctan2(np.gradient(path[start:, 1]), np.gradient(path[start:, 0]))
    )
    path[-5:, 7] = widths[-5:]
    return path


def inside_bay(path, position, yaw, ego_box):
    """The full width of the vehicle must fit inside the bay at release."""
    ox, oy, angle, hl, hw = ego_box
    target = math.radians(path[-1, 3])
    delta = yaw - target
    lateral = (position - path[-1, :2]) @ [-math.sin(target), math.cos(target)]
    lateral += ox * math.sin(delta) + oy * math.cos(delta)
    extent = abs(hl * math.sin(delta + angle)) + abs(hw * math.cos(delta + angle))
    return bool(
        abs(lateral) + extent < path[-1, 7] / 2 and np.linalg.norm(position - path[-1, :2]) < 0.8
    )


def cleared_turn(path, index, position, yaw, ego_box):
    """Allow normal speed only once the rear clears a completed turn."""
    if not 0 <= index < len(path) - 12 or not np.any(path[:index, 4]):
        return False
    ox, oy, angle, hl, hw = ego_box
    direction = math.radians(path[index, 3])
    forward = np.array([math.cos(direction), math.sin(direction)])
    delta = yaw - direction
    if math.cos(delta) < math.cos(math.radians(3)):
        return False
    tail = path[index : index + 13]
    if np.any(tail[:, 4]) or np.any(
        np.cos(np.deg2rad(tail[:, 3]) - direction) < math.cos(math.radians(2))
    ):
        return False
    last = np.flatnonzero(path[:index, 4])[-1]
    rear = hl * abs(math.cos(delta + angle)) + hw * abs(math.sin(delta + angle))
    if (position - path[last + 1, :2]) @ forward <= rear + abs(ox) + abs(oy):
        return False
    lateral = abs((position - path[index, :2]) @ [-forward[1], forward[0]])
    extent = hw * abs(math.cos(delta + angle)) + hl * abs(math.sin(delta + angle))
    return bool(
        lateral + abs(oy) + abs(ox * math.sin(delta)) + extent + 0.15 < tail[:, 7].min() / 2
    )


def select_bay(candidates, ego_box, parked):
    """Try the closest stop to the junction first. Freeze the path before asking."""
    checks = []
    for shift, path in candidates:
        check = {"shift_m": shift}
        checks.append(check)
        if path is None:
            check["result"] = "geometry"
            continue
        entry = steering_path(path)[-22:]
        gap = path_clearance(entry[0, :2], math.radians(entry[0, 3]), 0, entry, ego_box, parked)
        if math.isfinite(gap):
            check.update(result="static_conflict", gap=gap)
            continue
        check["result"] = "selected"
        return path, checks
    return None, checks


def reachable_bay(candidates, station, index, position, yaw, speed, ego_box, obstacles):
    """Recheck a blocked approach before making an offer.

    Candidates pair the last shared steering station with a control path.
    The caller keeps the chosen path fixed throughout the passenger dialogue.
    """
    for switch, path in candidates:
        if station > switch or not 0 <= index < len(path) - 1:
            continue
        gap = path_clearance(position, yaw, speed, path[index:], ego_box, obstacles)
        if math.isinf(gap):
            return switch
    return None


def rejoin_path(road, index, position, yaw, ego_box, parking_width, boundary):
    """Forward cubic from the stopped pose to a straight lane, ending before the crossing."""
    end = index + 13
    if index < 3 or end + 4 > boundary or boundary >= len(road):
        return None
    segment = road[index - 3 : end + 5]
    if np.any(segment[:, 4]) or np.any(segment[:, 5:7] != road[index, 5:7]):
        return None
    heading = math.radians(road[index, 3])
    direction = np.array([math.cos(heading), math.sin(heading)])
    side = np.array([-direction[1], direction[0]])
    if np.any(np.cos(np.deg2rad(segment[:, 3]) - heading) < math.cos(math.radians(2))):
        return None
    offset = position - road[index, :2]
    length = (road[end, :2] - position) @ direction
    if not 12 <= length <= 14 or math.cos(yaw - heading) < 0.9:
        return None
    path = road.copy()
    u = np.linspace(0, 1, end - index + 1)
    lateral = (offset @ side) * (1 - 3 * u**2 + 2 * u**3) + length * math.tan(yaw - heading) * u * (
        1 - u
    ) ** 2
    points = (
        position + (length * u)[:, None] * direction + (lateral - offset @ side)[:, None] * side
    )
    path[index : end + 1, :2] = points
    path[index:end, 3] = np.rad2deg(
        np.arctan2(np.gradient(points[:, 1]), np.gradient(points[:, 0]))
    )[:-1]
    path[index, 3] = math.degrees(yaw)
    bends = np.diff(np.unwrap(np.deg2rad(path[index : end + 1, 3])))
    if np.max(np.abs(bends)) > 0.22:
        return None
    # Screen the entire swept footprint against the union of the two lanes.
    corridor = segment.copy()
    corridor[:, :2] += side * (parking_width / 2)
    corridor[:, 7] += parking_width
    poses = np.column_stack([points, np.deg2rad(path[index : end + 1, 3])])
    if lane_room(corridor, poses, ego_box).min() < 0.03:
        return None
    return path


def return_clear(road, path, index, position, yaw, speed, ego_box, obstacles, boundary):
    """Check the remaining corridor and closing traffic from behind."""
    if index >= boundary or not math.isinf(
        path_clearance(position, yaw, speed, path[index : boundary + 1], ego_box, obstacles)
    ):
        return False
    angle = math.radians(road[index, 3])
    forward = np.array([math.cos(angle), math.sin(angle)])
    side = np.array([-forward[1], forward[0]])
    for x, y, a, hl, hw, vx, vy in obstacles:
        delta = np.array([x, y]) - road[index, :2]
        lateral = abs(delta @ side)
        width = hl * abs(math.sin(a - angle)) + hw * abs(math.cos(a - angle))
        if lateral > road[index, 7] / 2 + width:
            continue
        closing = np.array([vx, vy]) @ forward - speed
        behind = -delta @ forward
        if 0 <= behind <= hl + ego_box[3] + 1.5 + max(0, closing) * 4:
            return False
    return True
