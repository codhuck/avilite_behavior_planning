# When does the first maneuver need to change?

13 December 2026. The synchronous AVLite BasicSim runner used road segments
from Town06 and Town10HD, scripted tracks and a target speed of 3 m/s. These
are controlled simulations. No CARLA server, camera or LiDAR was involved.
The [previous selectors](behavior-motion-20261213.md) were frozen. The
experimental checks leave the installed profiles unchanged.

## Paired choices

At 1.50 s we saved the moving vehicle's state and ran both continuations.
The audit checks the checkpoint, features, random state and repeated traces.
The 40 conditions gave 80 continuations plus eight repeat drives. A winner
must finish by the deadline without contact or leaving the road. Two eligible
finishes within 50 ms tie. Counts below exclude repeats.

| Scene and request | On time | Contacts | Timeouts |
| --- | ---: | ---: | ---: |
| Bus, wait | 8/16 | 0 | 8 |
| Bus, prepare to pass | 11/16 | 0 | 5 |
| Bus, readiness rule | 9/16 | 0 | 7 |
| Crossing, react to priority | 20/24 | 4 | 0 |
| Crossing, yield early | 12/24 | 0 | 4 |

All fitted bus selectors requested preparation every time. All fitted crossing
selectors waited for priority. Each matched its corresponding fixed policy.

Four bus scripts varied the departure time and oncoming speed. Changing the
cancellation acknowledgement from 0 to 1.6 s reversed the winner in 1/8
pairs. Changing preparation from 0 to 6 s reversed 0/8. At crossings, changing
acknowledgement from 0 to 3 s reversed 4/12. In none of these comparisons did
the only timely choice switch to the opposite action. A preference based
on travel time alone can be fragile. In bus case 93200 with immediate
preparation and delayed acknowledgement, the margin was just 0.10 s.

The walker appeared at 1.45 s. In each pair the walker maintained speed or
accelerated after the initial decision. The winner reversed in 8/12 pairs,
including 4/12 where only one action met the deadline on each side and that
action differed. No selector could distinguish the two futures from the
recorded inputs at 1.50 s. The pairs share six approach layouts.

## Stopping before the crossing

After inspecting the failures we added an optional
[stopping reserve](../../planning/crossing_reserve.py) for one straight
crossing. It checks whether a visible pedestrian could reach the vehicle's
path before the vehicle clears it, allowing 3 m/s² acceleration up to 4 m/s.
If one more decision interval would consume the stopping margin, it requests
a hold. The margin includes track age, 250 ms for the next decision, braking
at 3 m/s² and a 0.5 m buffer. The coordinates and trigger assume this fixture.

We repeated each arm twice, giving 144 drives. The first 24 conditions are
diagnostic. The 12 additional conditions use three new scripts on each road,
two possible continuations and a fixed 1.2 s acknowledgement.

| Set and policy | On time | Contacts | Timeouts | Mean wait |
| --- | ---: | ---: | ---: | ---: |
| Diagnostic, frozen | 20/24 | 4 | 0 | 1.36 s |
| Diagnostic, with reserve | 12/24 | 0 | 0 | 10.22 s |
| Additional, frozen | 6/12 | 4 | 0 | 3.82 s |
| Additional, with reserve | 6/12 | 0 | 4 | 10.90 s |

No arm left the road. The reserve prevented the observed contacts at the
cost of longer waits. Four additional drives still failed to finish within
the observation window. These results do not establish general safety.

## Updating Diffusion Planner during motion

A separate CPU worker paused after five sampling steps while AVLite kept
moving. The first observation at 1.30 s contained no pedestrian. The second
at 1.45 s added the new track. The refresh transported the ego sample to the
new frame, added one pedestrian slot and reset solver history. We compared
proposals at the same vehicle position at 1.70 s, before the walker changed
speed. No proposal controlled the vehicle.

| Proposal | Decoder calls | Median worker time | Passed route check |
| --- | ---: | ---: | ---: |
| Original schedule, old input | 11 | 44.60 ms | 0/6 |
| Finish on old input | 12 | 50.61 ms | 0/6 |
| Refresh with walker masked | 12 | 55.06 ms | 0/6 |
| Refresh with new track | 12 | 55.22 ms | 6/6 |
| Restart on new input | 12 | 55.22 ms | 6/6 |

Restart discarded the first six decoder calls and used the remaining six.
The budget matches decoder calls only. Worker time excludes the planned wait
for the next observation. All 30 outputs arrived within 350 ms of launch.
All rejections were outside the route corridor. This check tests local path
geometry and route admission. It cannot establish collision avoidance or a
benefit over restarting. Only the final five-way comparison is included.

## Reproduction

From the plugin root, use an empty output directory and the AVLite environment.
MAPS points to the OpenDRIVE directory. PREVIOUS contains motion-final and
yield-visible with their models.json files. The last command requires a
separate nuPlan environment with the local Diffusion Planner extension
`diffusion_planner.research.refresh_sampler.SamplingSession` and a checkpoint
directory containing args.json and model.pth.

```sh
python tools/collect_switch_challenges.py --maps "$MAPS" --output "$OUT/matrix" --workers 4
python tools/check_switch_challenges.py --matrix "$OUT/matrix" --previous "$PREVIOUS" --output "$OUT/report.json"
python tools/check_crossing_reserve.py --matrix "$OUT/matrix" --model "$PREVIOUS/yield-visible/models.json" --output "$OUT/reserve"
python tools/check_switch_refresh.py --python "$DP_PYTHON" --checkpoint "$CHECKPOINT" --matrix "$OUT/matrix" --output "$OUT/refresh-final"
```
