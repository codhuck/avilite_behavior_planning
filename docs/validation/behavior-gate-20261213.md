# Reviewing path corrections before execution

13 December 2026. This experiment adds an optional veto to the [moving path
experiment](behavior-curves-20261213.md). All previous routing, cancellation
and ownership checks remain mandatory. No installed profile changed.

## Decision

The [review](../../planning/correction_review.py) samples the next 16 m at
0.5 m intervals. It estimates the closest traffic clearance at constant
actor velocity and the smallest distance to the road edge after stopping
with retained steering. Each margin saturates at 2 m. Keep the current path
if its speed cap would fall, either margin loses more than 5 cm, or neither
gains at least 10 cm. These are fixed experimental thresholds. They use
observations at the decision time. The review has no access to the scenario
clock, future tracks or outcome labels.

The reference uses the surveyed path. Refresh and restart execute any
admissible correction and log the review in shadow mode. Selective runs the
same refresh worker and enforces the veto. Each sampling window uses 12
decoder calls, including discarded calls on restart. The clock starts at
1.35 s and later launches follow at 7, 26, 32 and 38 m while moving.
A terminated run has fewer windows. The 350 ms cutoff covers the worker
only. We use a 24 s target and 35 s observation window.

## Results

On development turn 96110, the selective arm rejected the fourth suggestion.
The same candidate in the ordinary refresh trace reduced estimated stopping
margin from 1.81 to 1.13 m. Fallback finished in 27.55 s, identical to
reference. Refresh took 28.25 s and restart 27.85 s.

The [new conditions](../../scenarios/correction_review.py) include a
reverse curve, a single bend and two bypass geometries, each mirrored.
Each row covers eight BasicSim drives. The two CARLA conditions were
97000 and 97111 with fresh sequential resets, scripted vehicles and
simulator observations on a generated surface. CARLA prefixes varied.
All eight CARLA runs finished without contact, one of two per arm in time.

| Method | BasicSim clean finishes | In time | Contacts | Executed updates, BasicSim | Executed updates, CARLA |
| --- | ---: | ---: | ---: | ---: | ---: |
| Reference | 6/8 | 4/8 | 2 | — | — |
| Refresh | 6/8 | 4/8 | 2 | 13/34 | 2/10 |
| Selective | 6/8 | 4/8 | 2 | 0/34 | 0/10 |
| Restart | 6/8 | 4/8 | 2 | 13/34 | 3/10 |

The primary result is fallback. Selective matched all eight reference traces
in BasicSim. Of 34 proposals, 12 reached the veto. Nine lost braking room and
three lacked sufficient gain. The two S bends ended when the departing
scripted car reached the stationary ego. No deadline or contact benefit
over reference was established.

## Follow-up controls

A [separate conservative yield check](../../planning/departure_conflict.py)
projected possible departures from near standstill. In the two failed bends
it avoided contact in both reference and selective runs but missed the 35 s
cutoff. Additional reference replays matched all 700 ticks and finished at
37.10 s. If the other car stayed parked, both controls still waited at 35 s.
This heuristic remains isolated from the regular planner.

In eight further wide-aisle conditions, the review accepted two of 40 proposals.
The minimum measured body gaps increased by 13.2 and 8.3 cm over reference
in 97211 and 97301. The first took 0.05 s longer. These diagnostics were
added after the main comparison. They do not establish a general advantage.

## Reproduce

Use the same working environments and extended sampler as the
[previous study](behavior-curves-20261213.md). Choose an empty output root.
The CARLA suite needs an exclusive idle CARLA 0.9.16 server and matching
Python client. It temporarily generates an OpenDRIVE surface, then restores
the original map. It does not test camera or LiDAR observations.

```sh
for suite in development basic carla; do
  python tools/check_correction_review.py --python "$DP_PYTHON" --checkpoint "$CHECKPOINT" \
    --output "$OUT/$suite" --suite "$suite" --port 2290
done
python tools/check_review_diagnostics.py --python "$DP_PYTHON" --checkpoint "$CHECKPOINT" --output "$OUT/controls"
python tools/check_review_diagnostics.py --python "$DP_PYTHON" --checkpoint "$CHECKPOINT" --output "$OUT/late" --late
```

The BasicSim evaluation used two disjoint shards with --parts 2 and --part
0 or 1. The diagnostic runner uses a separate fixture factory. Each drive
records its decisions, per-tick poses and contacts. Model windows also store
input tensors, raw proposals and paths passed to local planning.
