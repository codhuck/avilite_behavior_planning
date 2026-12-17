# Late returns at a crossing and the 24-second target

These trials extend the [speed regulation experiment](behavior-stability-20261213.md).
The two changes are opt-in for the AVLite sensor fixture. The original
profiles and default controller are unchanged.

## Crossing approach

The first vehicle leaves the crossing and stops just outside the conflict
strip. The old controller accelerated while the strip looked empty.
If the vehicle reversed after the ego car had committed, the ego car
could stop yet still be in the path of the returning vehicle.

The [approach policy](../../planning/traffic_reserve.py) checks the tracked
edge of each vehicle, including a two-sigma allowance. If that edge is
within 4.5 m of the route and is moving away at less than 0.5 m/s or
has a stale measurement, the speed controller gets a 1.8 m/s ceiling
on the approach. This constraint applies until 3 m upstream of that
lane. It only reduces the existing acceleration request. The original
conflict veto, visibility checks and post-commitment stop remain active.
The policy has no input for the simulated reversal time or speed.

At each return speed, the [matrix](../../scenarios/traffic_reserve.py)
contains two repetitions at 11.00 s and one later reversal at 11.35 s.
The table gives the minimum distance in metres between swept vehicle
footprints for each run, in that order.

| Return speed | Baseline | Limited approach |
| --- | --- | --- |
| 1.5 m/s | 0.695, 0.666, 0 | 4.068, 3.920, 3.498 |
| 2.5 m/s | 0.555, 0.681, 0 | 4.027, 4.034, 3.560 |
| 3.5 m/s | 0.659, 0.672, 0 | 4.107, 3.868, 3.580 |

All three zero-clearance runs ended on a geometric overlap. The CARLA
contact sensor reported no impact in those runs. Kinematic participants
can intersect the swept body before a contact event is delivered. Both
indicators are recorded separately. On the six pairs in which both
versions finished, the slower approach cost 1.50–1.75 s.

## Earlier departure

A confirmed lead that has yet to pull away can allow a slow approach
up to 1.6 m/s. This requires a single fresh lead on the inside tangent,
six observations, position uncertainty at most 0.2 m and a measured
speed between −0.12 and 0.57 m/s (upper bound excluded). The controller
reserves 0.4 s of travel plus braking distance at 3 m/s² before both
the observation line and the original admission gap. The line lies
8.7 m upstream of the crossing. Only the existing following policy
can admit normal travel. The crossing guard still requires eleven
consecutive clear camera and LiDAR observations.

The [offline audit](../../tools/audit_traffic_reserve.py) computes two
separate optimistic bounds.

1. From the last observed stop by 24 s, allow instant acceleration to
   3 m/s and travel in a straight line to within 0.8 m of the goal.
   A missed deadline under these assumptions rules out arrival from
   that stop under the speed limit. An earlier departure can change it.
2. If the car stays behind the lead on the original tangent, project
   the goal onto that axis. Subtract the goal tolerance and add two
   2 m half-lengths and 1 m standstill clearance. Compare that position
   with the lead's maximum scripted progress by 24 s. The lead moves
   monotonically. Its scenario parameters are used only for scoring.

On the previous sixteen runs the first check ruled out twelve. In the
remaining four, the second check requires at least 39.004 m of lead
progress. The deficits were 3.253, 8.851, 11.558 and 13.444 m. This
second check depends on retaining the same following constraint even
as the route bends away. It cannot establish impossibility for a planner
that verifies path separation and ends following earlier.

## Reproduction

Use a dedicated CARLA 0.9.16 server with rendering enabled. The runner
loads its own surface and runs one trial at a time.

```bash
python tools/check_traffic_reserve.py --port 2290 --output /tmp/avlite-reserve
python tools/audit_traffic_reserve.py /tmp/avlite-reserve
python -m pytest --rootdir=.. --import-mode=importlib -q tests/test_traffic_reserve.py tests/test_traffic_recovery.py
```

Use the same command after an interruption. A manifest checks source
hashes and conditions before resuming. The audit requires all pairs.
It replays the tracks and acceleration limits, reprocesses three saved
sensor pairs per drive and compares participant labels over the common
part of each pair. A 45 s timeout with the vehicle stopped is a hold.
The pilot runs are separate. These are repetitions on one surveyed
surface with scripted participants and no learned trajectory correction.

## Outcomes and limitations

Of sixteen runs per arm, the baseline completed twelve and the modified
version completed fifteen. Neither left the test area. Both waited for
the stationary lead until the 45 s cutoff. The moving control was the
only on-time finish in each arm at 23.65 s. The paired audit checked
9,691 common ticks, 21,128 total ticks and 96 RGB and LiDAR samples.

In the four slower profiles the first speed above 0.2 m/s after 2 s
moved from a mean of 6.30 s to 2.925 s. Mean completion time increased
from 34.46 to 34.61 s and the minimum clearance fell from 4.882 to
4.270 m. Earlier staging remains experimental.

With no reversal the baseline finished in 30.70 s and the limited
version in 36.95 s. Side measurements dropped out near the gate. The
growing track uncertainty triggered an extra stop, followed by release
when the track expired. This is an unresolved observation problem.
Track expiry alone cannot establish that the crossing is clear.
