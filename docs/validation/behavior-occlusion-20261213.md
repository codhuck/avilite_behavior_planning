# A late pull-out and a missing neighbour

13 December 2026. These opt-in AVLite simulations revisit the
[approach policy](behavior-yield-20261213.md) on one surveyed S-bend.
The ego follows a reference route. No learned trajectory proposal is used.
CARLA 0.9.16 supplies ego physics and a collision sensor. Neighbours follow
scripted paths. Both backends use simulator tracks with faults inserted
between the world and the planner. The physical actors remain in the scene.

## When to leave the yielding area

At 3 m/s with a pull-out at 10.5 s, the previous cancellation check charged
another 1.5 s for starting from rest while the ego was already moving at
2.95 m/s. The [rolling check](../../scenarios/occlusion.py) requires 0.4 s
at or above 80% of cruise on the active route, fresh observations and a
single identified rear neighbour. Close to the yielding area it can retry
a stopped-body conflict for that neighbour using 0.2 s plus observation age.
Braking, the 5 s stopped dwell and the 0.5 m clearance requirement remain.
Other actors retain the original check.

In development the shorter allowance alone caused an overlap at 28.7 s
after a stop just short of the goal. The [terminal check](../../planning/occlusion.py)
now also requires time for the remaining distance at target speed, a 1.35 s
speed taper, a full stationary check and observation age. The taper is a
fixture-specific estimate. A separate early conflict can permit motion only
toward a verified refuge when the ego has sufficient longitudinal separation.
Each decision reassesses the route. The rear actor travels straight at up
to 2 m/s. The separation test assumes the ego can sustain progress.

| Ego target | Neighbour start | Previous finish | Rolling finish |
| --- | --- | --- | --- |
| 2.75 m/s | 9.5 s | Overlap at 15.3 s | 37.95 s |
| 3 m/s | 9.5 s | 38.20 s | 38.20 s |
| 3 m/s | 10.25 s | 38.95 s | 38.70 s |
| 3 m/s | 10.5 s | 39.20 s | 21.80 s |
| 3 m/s | 11.5 s | 21.80 s | 21.80 s |
| 3.25 m/s | All four starts | 20.50 s | 20.50 s |

At 2.75 m/s the other three times were unchanged at 38.65, 38.90 and
39.90 s respectively for starts at 10.25, 10.5 and 11.5 s. Across the 12
CARLA pairs the previous policy completed 11 runs, 5 within 24 s. The
revised policy completed 12, 6 within 24 s. Minimum revised gap was 1.320 m.
The previous overlap was detected by swept footprints only. After each
revised finish a separate geometric calculation held the ego fixed for
5 s and swept the scripted neighbours, enclosing each vehicle in a circle
around a 5 by 2.2 m rectangle. The smallest calculated gap was 4.57 m.

## Observation faults

The [monitor](../../planning/occlusion.py) retains unresolved identities and
resets quiet time on loss. Association requires one match in both directions
using heading, size and reachable position. Two plausible IDs keep the
decision unresolved. If already committed ahead of the neighbour, the ego
may continue toward the verified yielding area only while the upper bound
on the missing car's progress still leaves enough space. Otherwise it yields.

The six temporary cases cover a 250 ms gap, a stationary return under a
new ID, a departure hidden for 1.5 s, a moving car hidden for 750 ms,
two competing detections for 600 ms after a gap and a late rear dropout.
Three more remove the detection for the rest of the run, including one
after passing the neighbour. BasicSim mirrors each condition. CARLA uses
one direction. The observation period is 50 ms and replanning is at 200 ms.

| Temporary loss | Finished by 45 s | By 24 s | Overlaps | Minimum gap |
| --- | ---: | ---: | ---: | ---: |
| BasicSim, previous | 10/12 | 6 | 2 | 0 m |
| BasicSim, revised | 12/12 | 6 | 0 | 1.262 m |
| CARLA, previous | 6/6 | 0 | 0 | 1.559 m |
| CARLA, revised | 6/6 | 0 | 0 | 1.302 m |

With permanent loss the revised policy was still yielding at 45 s in
6/6 BasicSim and 3/3 CARLA runs. These are incomplete missions. The previous
policy finished all nine despite the unresolved loss. The revised
policy needs positive evidence of clearance to recover.

On the previous 26 BasicSim controls all finish times were unchanged.
On 60 boundary cases the count within 24 s rose from 18 to 30. All 86
finished, with at least 0.601 m clearance. The grid includes development
conditions and mirrored runs. These are descriptive comparisons on one
bend. Camera and LiDAR perception, other traffic models and generalization
to other roads remain untested here.

## Reproduction

Run from the plugin checkout with AVLite and the CARLA Python API installed.
Use one dedicated CARLA server on port 2290. The runner loads an OpenDRIVE
test pad. Use separate output directories for each backend and policy.

```bash
python tools/check_occlusion.py --suite regression --output out/bends
python tools/check_occlusion.py --suite loss --control --output out/loss-old
python tools/check_occlusion.py --suite loss --output out/loss
for suite in speed loss
do
    python tools/check_occlusion.py --suite "$suite" --carla-port 2290 --control --output "out/carla-$suite-old"
    python tools/check_occlusion.py --suite "$suite" --carla-port 2290 --output "out/carla-$suite"
done
```

Inspect each `drive.json` for telemetry, overlap, contacts, area violations
and mission state. Runs stop at completion, contact or 45 s. A clean finish
by 24 s counts as on time. An unresolved hold never counts as a finish.
