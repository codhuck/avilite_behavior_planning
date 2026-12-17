"""Fixed 50 ms observed deadline for the whole BasicSim step on two unseen layouts."""

if not __name__.startswith("avlite.plugins."):
    import argparse
    import gzip
    import hashlib
    import json
    import time
    from dataclasses import replace
    from pathlib import Path

    from check_passenger import sim

    LAYOUTS = {
        "south_gate": dict(
            fork=18, shift=2, stops={"main": (40, -6), "central": (46, -0.4), "east": (44, 5.5)}
        ),
        "library": dict(
            fork=24, shift=8, stops={"main": (47, 5.5), "central": (49, 0.6), "east": (45, -6.0)}
        ),
    }
    SETTINGS = dict(step_ms=50, reply_after=5, drop_by=90, park_by=135, closing=4)

    def drive(name, mode, answer, reference):
        layout = LAYOUTS[name]
        site = replace(
            sim.campus(shift=layout["shift"]), name=name, fork=layout["fork"], stops=layout["stops"]
        )
        with sim.shuttle_settings():
            ride = sim.Ride(site, mode=mode)
            p = ride.plan
            times = []
            mismatch = 0
            replied = False
            try:
                for i in range(2700):
                    t = i * 0.05
                    flow = [
                        sim.box(x - 2, -15, x + 2, -13)
                        for x in (85 - 3 * t + 9 * j for j in range(6))
                        if -6 < x < site.stage + 22
                    ]
                    if t >= SETTINGS["closing"]:
                        x, y = site.stops["main"]
                        flow.append(sim.box(x - 2, y - 1, x + 2, y + 1))
                    snapshot = hashlib.sha256(b"".join(obj.wkb for obj in flow)).hexdigest()
                    mismatch += int(reference.setdefault(i, snapshot) != snapshot)
                    scene = sim.Scene(ride.ex.elapsed_sim_time, tuple(flow), following=True)
                    started = time.perf_counter()
                    if not i:
                        p.start(
                            sim.Trip(
                                "main",
                                True,
                                drop_by=SETTINGS["drop_by"],
                                park_by=SETTINGS["park_by"],
                            )
                        )
                    if (
                        p.offer
                        and not replied
                        and t + 1e-8 >= p.offer["expires"] - p.window + SETTINGS["reply_after"]
                    ):
                        p.submit(
                            answer,
                            version=p.trip.version,
                            message_id="reply",
                            offer_id=p.offer["id"],
                        )
                        replied = True
                    ride.tick(scene)
                    times.append((time.perf_counter() - started) * 1000)
                    if p.state in ("ASSISTANCE", "COMPLETE") and abs(ride.trace[-1][4]) < 0.02:
                        break
                expected = "east" if answer == "второй вход" else "central"
                done = (
                    p.state == "COMPLETE"
                    and p.target == expected
                    and not (ride.contacts or ride.outside or mismatch)
                )
                late = sum(dt > SETTINGS["step_ms"] for dt in times)
                stats = dict(
                    layout=name,
                    mode=mode,
                    answer=answer,
                    completed=done,
                    strict_success=done and not late,
                    over_budget=late,
                    peak_ms=max(times),
                    ticks=len(times),
                    mismatches=mismatch,
                    contacts=ride.contacts,
                    outside=ride.outside,
                    state=p.state,
                )
                return dict(stats=stats, timings=times, trace=ride.trace, events=p.log.events)
            finally:
                ride.close()

    if __name__ == "__main__":
        parser = argparse.ArgumentParser()
        parser.add_argument("folder", type=Path)
        folder = parser.parse_args().folder
        folder.mkdir(exist_ok=False)
        modes = ("rules", "hold", "replan", "preserve")
        (folder / "protocol.json").write_text(
            json.dumps(dict(layouts=LAYOUTS, settings=SETTINGS, modes=modes), indent=2)
        )
        results = []
        for name in LAYOUTS:
            reference = {}
            for mode in modes:
                for j, answer in enumerate(("второй вход", "третий вход")):
                    run = drive(name, mode, answer, reference)
                    with gzip.open(folder / f"{name}-{mode}-{j}.json.gz", "xt") as f:
                        json.dump(run, f, ensure_ascii=False)
                    results.append(run["stats"])
                    print(
                        name,
                        mode,
                        j,
                        run["stats"]["state"],
                        run["stats"]["over_budget"],
                        flush=True,
                    )
        (folder / "summary.json").write_text(json.dumps(results, ensure_ascii=False, indent=2))
