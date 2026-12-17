# Crossing decisions and path updates in closed loop

13 December 2026. The experiment used AVLite BasicSim with scripted pedestrians
and straight segments from Town06 and Town10HD. The vehicle started each
comparison in motion with a 3 m/s target. The completion deadline was 24 s
and the observation window was 30 s. No installed profile changed.

## When to release a hold

The [previous stopping reserve](behavior-switch-20261213.md) could hold
indefinitely when a pedestrian turned back. Releasing after 0.6 s of steady
walking caused 14 contacts in 36 exploratory trials with later acceleration.
We discarded that rule. These 36 trials informed development.

The [new monitor](../../planning/crossing_probe.py) checks the visible track
at 50 ms control intervals. It remembers a possible conflict and can begin
braking before the next behavior tick. It releases a voluntary hold after
0.5 s of continuous outward motion above 0.2 m/s outside the priority zone,
or after the pedestrian clears the crossing. A missing track cannot clear
a latched hold. The existing right-of-way and route checks still apply.
The [fixture](../../scenarios/crossing_loop.py) also requests faster planning
at release and near the goal. This comparison includes both changes.

| Conditions | Within 24 s, previous → new | Timeouts, previous → new | Mean wait, previous → new |
| --- | ---: | ---: | ---: |
| Previous 36 crossings | 18 → 18 | 4 → 2 | 10.45 → 10.26 s |
| Later sprint, 36 variations | 36 → 36 | 0 → 0 | 3.81 → 3.61 s |
| Slow, pause and retreat, 6 | 0 → 6 | 6 → 0 | 26.45 → 1.62 s |
| Matched acceleration, 6 | 6 → 6 | 0 → 0 | 3.33 → 3.08 s |

Both arms ran from matching prefixes in each of 84 conditions. No contact
or boundary violation was recorded in these 168 drives. The two remaining
timeouts (94300 and 94310) resumed at 23.85 s and reached the goal at 32.30 s
in separate extended observations. Their original scores stand.

## Did diffusion affect the vehicle?

The [runner](../../tools/check_moving_refresh.py) repeated six approaches
with two future walker speeds apiece. All four arms used the new monitor
and a reactive request. The worker started at 1.35 s. It could receive
a new track at 1.50 s and had 350 ms from launch to return a proposal.
Each model arm used 12 decoder calls. Restart discarded the first six.
The simulator checked each path at 1.70 s, with the same pre-release trace.
Wall-clock inference timing excludes subsequent route validation.

The [adapter](../../scenarios/moving_refresh.py) checks request ownership,
observation age, priority, cancellation and route clearance. It applies a
bounded lateral correction to the active FOLLOW path and keeps the speed
envelope and controller. A rejected correction leaves the reference in place.
A later handover starts from the surveyed route. We checked the path suffix
used by the local planner, the steering command and the simulated car position.

| Method | Applied | Completed | Within 24 s | Median worker time |
| --- | ---: | ---: | ---: | ---: |
| Reference | — | 12 | 6 | — |
| Finish with old input | 0/12 | 12 | 6 | 44.47 ms |
| Refresh | 12/12 | 12 | 6 | 51.15 ms |
| Restart | 12/12 | 12 | 6 | 51.03 ms |

All stale proposals left the permitted corridor and fell back to the reference.
No run recorded contact or a boundary violation. The largest lateral change
per drive relative to the reference ranged from 4 to 24 mm. Mean wait was
9.83 s in every arm. The model changed steering but provided no measured
completion benefit. These six straight approaches test a single correction.
They cannot establish performance in CARLA, with sensor noise or on turns.

## Run the comparison

Use the same environments and matrix as in the [paired study](behavior-switch-20261213.md).
Set MATRIX to that study's matrix directory, PREVIOUS to the earlier training
output and OUT to a new directory. The second command needs the extended
Diffusion Planner environment and checkpoint.

```sh
python tools/check_crossing_loop.py --matrix "$MATRIX" --model "$PREVIOUS/yield-visible/models.json" --output "$OUT/matched"
python tools/check_moving_refresh.py --matrix "$MATRIX" --python "$DP_PYTHON" --checkpoint "$CHECKPOINT" --output "$OUT/drives"
```

The first command supports disjoint shards via --part and --parts. The
recorded experiment used four shards. Each part records both policies for
every assigned condition. The second command writes a summary, raw inputs,
proposals, accepted paths and full drive traces.
