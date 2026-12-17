"""Extract OpenDRIVE forks and background routes for tools/drive_city.py."""

if __name__ == "__main__":
    import argparse
    import json
    import math
    import random
    from pathlib import Path

    import carla

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("town", choices=["Town12", "Town13"])
    parser.add_argument("maps", type=Path, help="CarlaUE4/Content/Carla/Maps folder")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    town = args.town
    out = args.output
    out.mkdir(exist_ok=True, parents=True)
    if any((out / (town + suffix)).exists() for suffix in (".json", "-traffic.json")):
        parser.error("Use a new destination for each map revision.")
    m = carla.Map(town, (args.maps / town / "OpenDrive" / (town + ".xodr")).read_text())

    def delta(w, p):
        return (w.transform.rotation.yaw - p.transform.rotation.yaw + 180) % 360 - 180

    def trace(w, n, rev=False):
        route = [w]
        for _ in range(n):
            rr = w.previous(1) if rev else w.next(1)
            if not rr:
                break
            u = min(rr, key=lambda u: abs(delta(u, w)))
            if abs(delta(u, w)) > 14 or u.lane_width < 2.8:
                break
            if rev and u.is_junction:
                break
            route.append(u)
            w = u
        return route

    def pack(w):
        t = w.transform
        p = t.location
        return [
            round(p.x, 3),
            round(p.y, 3),
            round(p.z, 3),
            round(t.rotation.yaw, 3),
            w.is_junction,
            w.road_id,
            w.lane_id,
            round(w.lane_width, 2),
        ]

    res = []
    for w in m.generate_waypoints(6):
        if w.is_junction or w.lane_width < 2.9:
            continue
        oo = w.next(6)
        if len(oo) < 2:
            continue
        while len(w.next(1)) == 1 and not w.next(1)[0].is_junction:
            w = w.next(1)[0]
        oo = w.next(1.25)
        if len(oo) < 2:
            continue
        back = trace(w, 180, True)
        if len(back) < 65:
            continue
        routes = []
        for o in oo:
            r = trace(o, 105)
            if len(r) < 50:
                continue
            while len(r) > 50 and (r[-1].is_junction or any(p.is_junction for p in r[-8:])):
                r.pop()
            if len(r) <= 50:
                continue
            if any(
                rr[-1].transform.location.distance(r[-1].transform.location) < 20 for rr in routes
            ):
                continue
            routes.append(r)
        if len(routes) < 2:
            continue
        fork = pack(w)
        if any(math.dist(fork[:2], a["fork"][:2]) < 18 for a in res):
            continue
        adj = w.get_right_lane()
        if not adj or adj.lane_type != carla.LaneType.Driving:
            adj = w.get_left_lane()
        alt = bool(adj and adj.lane_type == carla.LaneType.Driving and abs(delta(adj, w)) < 15)
        pts = list(reversed(back))
        straight = max(abs(delta(u, w)) for u in pts)
        res.append(
            dict(
                fork=fork,
                back=[pack(u) for u in pts],
                routes=[[pack(u) for u in r] for r in routes],
                angles=[round(delta(r[-1], w)) for r in routes],
                adjacent=alt,
                curve=round(straight),
            )
        )
    res.sort(
        key=lambda t: (len(t["angles"]), t["adjacent"], len(t["back"]) - t["curve"]), reverse=True
    )
    (out / (town + ".json")).write_text(json.dumps(res))

    points = m.generate_waypoints(11)
    all_routes = {}
    for index in (0, 5, 9, 7, 6, 118 if town == "Town12" else 122):
        a = res[index]
        center = a["fork"]
        near = [
            w
            for w in points
            if not w.is_junction
            and 28 < math.dist(pack(w)[:2], center[:2]) < 145
            and abs(w.transform.location.z - center[2]) < 8
            and min(math.dist(pack(w)[:2], p[:2]) for p in a["back"][::4]) > 3.6
        ]
        random.Random(index).shuffle(near)
        all_routes[index] = [[pack(p) for p in trace(w, 310)[::2]] for w in near[:70]]
        print(index, len(all_routes[index]))
    (out / (town + "-traffic.json")).write_text(json.dumps(all_routes))
