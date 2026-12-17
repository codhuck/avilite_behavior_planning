"""Audit complete matched sets, export descriptive and paired statistics."""

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np


def paired(difference, seed=1215, blocks=None):
    """Rows are fixed families, columns are matched trials within each family."""
    rng = np.random.default_rng(seed)
    wins = int((difference > 0).sum())
    losses = int((difference < 0).sum())
    # Families with identical seeds (the gap triplets) are resampled together.
    # An exact paired sign flip reduces to McNemar for independent binary pairs.
    if blocks is None:
        blocks = [[i] for i in range(len(difference))]
    boot = np.zeros(10000)
    null = Counter({0: 1})
    for block in blocks:
        row = difference[block].sum(axis=0)
        boot += rng.choice(row, size=(len(boot), len(row))).mean(axis=1) / len(difference)
        for shift in row[row != 0]:
            counts = Counter()
            for k, num in null.items():
                counts[k + int(shift)] += num
                counts[k - int(shift)] += num
            null = counts
    exact = sum(v for k, v in null.items() if abs(k) >= abs(difference.sum())) / sum(null.values())
    lo, hi = np.quantile(boot, [0.025, 0.975])
    return dict(
        wins=wins,
        losses=losses,
        ties=difference.size - wins - losses,
        delta_pp=100 * float(difference.mean()),
        lo_pp=100 * float(lo),
        hi_pp=100 * float(hi),
        p=exact,
    )


def audit_drivers(record, profile):
    """Replay from recorded inputs at physics rate, including non-decision ticks."""
    import sys

    from _bootstrap import load_plugin

    parent = str(Path(__file__).resolve().parents[2])
    if parent not in sys.path:
        sys.path.insert(0, parent)
    load_plugin()
    from avlite_coordination_demo.scenarios.recovery_study import DT, Scene, Trial
    from avlite_coordination_demo.scenarios.recovery_traffic import Traffic

    r = record["result"]
    trial = Trial.generate(r["family"], r["seed"])
    frames = record["ego_inputs"]
    trace = record["trace"]
    if (
        trial.digest() != r["traffic_sha"]
        or len(frames) != round(r["time"] / DT)
        or len(trace) != (len(frames) + 7) // 8
    ):
        raise ValueError("Incomplete reactive trial")
    traffic = Traffic(trial, profile)
    for i, frame in enumerate(frames):
        scene = Scene(i * DT, *frame, trial.speed, traffic.current)
        if not scene.valid():
            raise ValueError("Invalid driver input")
        if i % 8 == 0:
            row = trace[i // 8]
            if (row["t"], row["x"], row["y"], row["v"]) != (scene.stamp, *frame[:3]) or row[
                "tracks"
            ] != [vars(o) for o in traffic.current]:
                raise ValueError("Traffic replay mismatch")
        traffic.advance(scene)
    if any(r[key] != v for key, v in traffic.metrics().items()):
        raise ValueError("Driver outcome mismatch")


def analyze(directory):
    protocol = json.loads((directory / "protocol.json").read_text())
    families = protocol["families"]
    modes = protocol["modes"]
    n = protocol["count"]
    with (directory / "runs.csv").open() as f:
        rows = list(csv.DictReader(f))
    if len(rows) != n * len(families) * len(modes):
        raise ValueError("Incomplete run matrix")
    profile = protocol.get("traffic", "script")
    reference = next(
        (
            m
            for m in (
                "guided_refresh",
                "guided",
                "refresh",
                "diffusion",
                "interactive",
                "opportunity",
                "recovery",
            )
            if m in modes
        ),
        None,
    )
    if reference not in modes:
        raise ValueError("Include interactive, opportunity or recovery mode")
    groups = {}
    observations = {}
    for r in rows:
        key = (r["family"], int(r["seed"]))
        mode = r["mode"]
        path = directory / f"{key[0]}-{key[1]}-{mode}.json"
        record = json.loads(path.read_text())
        outcome = record["result"]
        if outcome.get("course") != protocol.get("course", {}).get("course"):
            raise ValueError(f"Course mismatch in {path}")
        if {k: str(v) for k, v in outcome.items()} != r or outcome["success"] != int(
            r["reason"] == "complete"
        ):
            raise ValueError(f"Manifest mismatch in {path}")
        group = groups.setdefault(key, {})
        if mode in group or mode not in modes or key[0] not in families:
            raise ValueError(f"Duplicate or unexpected case in {path}")
        group[mode] = outcome
        trace = record["trace"]
        if len(trace) != outcome["decisions"] or not trace:
            raise ValueError(f"Trace mismatch in {path}")
        if profile != "script":
            audit_drivers(record, profile)
        observations.setdefault(key, {})[mode] = trace
    differences = {m: [] for m in modes if m != reference}
    distinct = {m: 0 for m in differences}
    stats = []
    family_stats = []
    max_spread = 0.0
    changed_traffic = 0
    blocks = {}
    for idx, family in enumerate(families):
        keys = sorted(k for k in groups if k[0] == family)
        if len(keys) != n or any(set(groups[k]) != set(modes) for k in keys):
            raise ValueError(f"Unmatched methods for {family}")
        blocks.setdefault(tuple(k[1] for k in keys), []).append(idx)
        for k in keys:
            traces = observations[k]
            if len({r["traffic_sha"] for r in groups[k].values()}) != 1:
                raise ValueError(f"Unmatched schedule in {k}")
            speeds = [tr[0]["v"] for tr in traces.values()]
            max_spread = max(max_spread, max(speeds) - min(speeds))
            changed = False
            for ticks in zip(*traces.values()):
                if any(
                    (row["t"], row["tracks"]) != (ticks[0]["t"], ticks[0]["tracks"])
                    for row in ticks
                ):
                    if profile == "script" or ticks[0]["t"] == 0:
                        raise ValueError(f"Traffic differs at common ticks in {k}")
                    changed = True
            changed_traffic += int(changed)
            for m in differences:
                distinct[m] += int(
                    any(a["action"] != b["action"] for a, b in zip(traces[m], traces[reference]))
                )
        for m in differences:
            differences[m].append(
                [groups[k][reference]["success"] - groups[k][m]["success"] for k in keys]
            )
        for m in modes:
            use = [groups[k][m] for k in keys]
            family_stats.append(
                dict(
                    family=family,
                    mode=m,
                    n=n,
                    complete=sum(r["success"] for r in use),
                    contact=sum(r["reason"] == "contact" for r in use),
                    timeout=sum(r["reason"] == "timeout" for r in use),
                    boundary=sum(r["reason"] == "boundary" for r in use),
                )
            )
    for m in modes:
        use = [g[m] for g in groups.values()]

        def total(name):
            return sum(r[name] for r in use)

        stats.append(
            dict(
                mode=m,
                n=len(use),
                complete=total("success"),
                rate=100 * total("success") / len(use),
                contact=sum(r["reason"] == "contact" for r in use),
                timeout=sum(r["reason"] == "timeout" for r in use),
                boundary=sum(r["reason"] == "boundary" for r in use),
                background_contact=sum(r["reason"] == "background_contact" for r in use),
                responding_runs=sum(r.get("response_updates", 0) > 0 for r in use),
                penalized_s=float(
                    np.mean([r["time"] if r["success"] else protocol["timeout"] for r in use])
                ),
                changes=total("changes"),
                moving=total("moving"),
                aborts=total("aborts"),
                sensor=total("sensor"),
                decisions=total("decisions"),
                overlap=total("overlap"),
                median_p95_ms=float(np.median([r["p95_ms"] for r in use])),
            )
        )
    comparisons = [
        dict(
            reference=reference,
            baseline=m,
            divergent=distinct[m],
            **paired(np.array(values), blocks=list(blocks.values())),
        )
        for m, values in differences.items()
    ]
    for name, results in [("summary", stats), ("paired", comparisons), ("families", family_stats)]:
        if not results:
            continue
        with (directory / (name + ".csv")).open("w") as f:
            w = csv.DictWriter(f, fieldnames=list(results[0]))
            w.writeheader()
            w.writerows(results)
    audit = dict(
        rows=len(rows),
        traffic=profile,
        different_traffic_at_common_ticks=changed_traffic,
        pairs=len(groups),
        max_initial_speed_spread=max_spread,
        unique_schedules=len({r["traffic_sha"] for r in rows}),
        protocol_sha=hashlib.sha256((directory / "protocol.json").read_bytes()).hexdigest(),
    )
    (directory / "audit.json").write_text(json.dumps(audit, indent=2))
    return audit


if __name__ == "__main__":
    import sys

    for arg in sys.argv[1:]:
        print(arg, analyze(Path(arg)))
