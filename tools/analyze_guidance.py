"""Summarize the paired CARLA experiment after replaying every model request."""

import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

MODES = ("interactive", "diffusion", "refresh", "guided", "guided_refresh")


def initial_check(runs):
    """Only align the first request. Later requests may follow different ego motion."""
    first = [r["refinements"][0] if r["refinements"] else None for r in runs[1:]]
    if not any(first):
        return None
    if not all(first):
        raise ValueError("Missing first proposal in a comparison arm")
    keys = {(e["action"], e["phase"], e["start"], e["seed"]) for e in first}
    if len(keys) != 1:
        raise ValueError("First requests differ")
    t = first[0]["start"]
    # Compare through the midpoint observation, before any proposed correction is released.
    frames = round(t / 0.05) + 4
    original = runs[0]["ego_inputs"][:frames]
    if any(r["ego_inputs"][:frames] != original for r in runs[1:]):
        raise ValueError("Different observations before the first correction")
    return first


def verify_cell(folder, modes):
    audit = json.loads((folder / "replay.json").read_text())
    if audit["protocol_sha"] != hashlib.sha256((folder / "protocol.json").read_bytes()).hexdigest():
        raise ValueError(f"Replay is for another protocol in {folder}")
    if audit["rows"] != audit["pairs"] * len(modes):
        raise ValueError("Partial replay")
    with (folder / "events.csv").open() as f:
        events = list(csv.DictReader(f))
    if (
        len(events) != audit["requests"]
        or sum(int(e["controls"]) for e in events) != audit["controls"]
    ):
        raise ValueError("Incomplete event log")
    return events


def summarize(root):
    from analyze_courses import export

    with (root / "all_runs.csv").open() as f:
        rows = list(csv.DictReader(f))
    cells = defaultdict(dict)
    for row in rows:
        key = (row["course"], row["traffic"], row["seed"])
        if row["mode"] in cells[key]:
            raise ValueError("Duplicate trial")
        cells[key][row["mode"]] = row
    if not cells or any(set(group) != set(MODES) for group in cells.values()):
        raise ValueError("Expected all five comparison arms")

    events = []
    for course, traffic in sorted({(c, t) for c, t, _ in cells}):
        folder = root / f"{course}_{traffic}"
        events.extend(dict(traffic=traffic, **e) for e in verify_cell(folder, MODES))
    first_rows = []
    changed = Counter()
    for (course, traffic, seed), group in cells.items():
        folder = root / f"{course}_{traffic}"
        records = [json.loads((folder / f"mixed-{seed}-{m}.json").read_text()) for m in MODES]
        for mode, record in zip(MODES, records, strict=True):
            if {k: str(v) for k, v in record["result"].items()} != {
                k: v for k, v in group[mode].items() if k != "traffic"
            }:
                raise ValueError("Run manifest does not match trial")
            changed[mode] += any(
                a["action"] != b["action"] for a, b in zip(records[0]["trace"], record["trace"])
            )
        first = initial_check(records)
        if first is None:
            continue
        for mode, e in zip(MODES[1:], first, strict=True):
            first_rows.append(
                dict(
                    course=course,
                    traffic=traffic,
                    seed=seed,
                    mode=mode,
                    action=e["action"],
                    start=e["start"],
                    end=e["end"],
                    first_m=float(np.linalg.norm(e["prediction"][0]))
                    if "prediction" in e
                    else None,
                    changed=int(bool(e["controls"])),
                )
            )
    totals = []
    for mode in MODES:
        runs = [r for r in rows if r["mode"] == mode]
        ev = [e for e in events if e["mode"] == mode]
        initial = [e for e in first_rows if e["mode"] == mode]
        elapsed = [float(e["elapsed_ms"]) for e in ev if int(e["nfe"]) == 12]
        if len(ev) != sum(int(r["requests"]) for r in runs):
            raise ValueError("Incomplete proposal log")
        counts = Counter(r["reason"] for r in runs)
        totals.append(
            dict(
                mode=mode,
                n=len(runs),
                complete=counts["complete"],
                timeout=counts["timeout"],
                contact=counts["contact"],
                sensor=sum(int(r["sensor"]) for r in runs),
                boundary=counts["boundary"],
                background_contact=counts["background_contact"],
                requests=len(ev),
                full=len(elapsed),
                first_jump=sum(e["end"] == "discontinuous_start" for e in ev),
                later_jump=sum(e["end"] == "discontinuous_path" for e in ev),
                applied=sum(int(e["controls"]) > 0 for e in ev),
                at_entry=sum(int(e["controls"]) > 0 and e["phase"] == "entry" for e in ev),
                runs_changed=sum(int(r["controls"]) > 0 for r in runs),
                control_ticks=sum(int(r["controls"]) for r in runs),
                behavior_changed=changed[mode],
                first_requests=len(initial),
                first_applied=sum(e["changed"] for e in initial),
                first_rejected_jump=sum(e["end"] == "discontinuous_start" for e in initial),
                median_ms=float(np.median(elapsed)) if elapsed else None,
                p95_ms=float(np.percentile(elapsed, 95)) if elapsed else None,
            )
        )
    export(root / "guidance.csv", totals)
    export(root / "events.csv", events)
    export(root / "first_requests.csv", first_rows)
    return len(rows)


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    print(summarize(p.parse_args().root), "trials verified")
