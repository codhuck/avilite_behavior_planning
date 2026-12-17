# Following a vehicle on a bend and recognizing it after a bus passes

13 December 2026. This opt-in experiment builds on the
[multi-vehicle crossing](behavior-multitrack-20261213.md). Both arms use
the same AVLite behavior task, RGB road patch and LiDAR clusters. The
comparison is against the previous tracking policy, including its full
route head-start calculation and four-second prediction limit.

The revised arm has since received [a continuous limiter and bus
fragment handling](behavior-stability-20261213.md). The tables here
describe the earlier run. Use the stability comparison for the current code.

## Decision rules

On the inside tangent the original rule waits for a gap that would let
the ego drive the remaining route at 3 m/s without catching the leader.
A leader moving at 2 m/s has to get about 26 m ahead on the initial
approach. The revised [gap policy](../../planning/traffic_follow.py)
requires observed motion before departure. It subtracts both half lengths,
one metre of clearance and a two-sigma margin from centre separation.
It budgets 0.4 s of response time and braking at 3 m/s², assuming the
leader could already be stopped. The lower of the stopping and following
speed limits constrains the requested acceleration at every simulation
step. A missing lead or insufficient reserve vetoes movement.

The [task command filter](../../scenarios/traffic_recovery.py) runs after
the active controller produces its command. AVLite can replace a controller
on each change of skill. An early pilot attached the limiter to the initial
controller and lost it on handover. The final runner records the request,
bound and filtered output for comparison with the last command sent.

On transverse lanes the live filter still expires after four seconds.
[Identity memory](../../perception/occluded_identity.py) fits a speed
to recent measured positions. A measured bus must intersect the line
of sight to the lost track's estimated centre. A new detection can recover
an ID within ten seconds if lane, length and predicted position agree
and the match is unique in both directions. Only the ID is recovered.
The new filter estimates velocity from scratch. A screened conflict
inside the crossing stays unresolved if association fails. The timeout
alone cannot authorize motion.

## Protocol

The case list fixes the old and new policy runs in pairs. Three conditions
repeat the earlier pull-out, stationary car behind a bus and late re-entry.
The other conditions use an alternate bend with a different tangent.
They vary departure time, speed, stopping and restarting, travel direction
and how long the bus blocks the view. The last two pairs were reserved
after the controller pilot. All trials share the same flat CARLA surface
and vehicle models. Traffic follows scripted paths. Only the ego reacts.

From the plugin checkout with the CARLA API installed, use an idle dedicated
server with rendering enabled. The runner temporarily replaces the map.
The output directory supports resuming with unchanged sources and cases.

```bash
python tools/check_traffic_recovery.py --port 2290 --output /tmp/avlite-recovery
python tools/audit_traffic_recovery.py /tmp/avlite-recovery
python -m pytest --rootdir=.. --import-mode=importlib -q tests/test_traffic_recovery.py
```

The audit checks the source manifest and the traffic script at common ticks.
It replays recorded cluster lists and vetoes, checks filtered commands, and
reprocesses selected raw sensor pairs. Time stopped counts every 50 ms step
below 0.05 m/s. Response time starts when the scripted leader departs and
ends when ego speed first exceeds 0.2 m/s. To quantify speed fluctuations,
the audit sums all decreases in speed from departure to the 30 m mark on
the tangent axis, before the end of either route. This is a descriptive
measure of speed changes, including deliberate braking.

The largest bounded gap in detections on the far lane during the first
bus pass determines the ID comparison. The audit checks that the track
at both ends matches the same scripted actor within 2 m. Matching uses
withheld labels after the drive. A recovered ID does not count as a
continuous observation while a vehicle is hidden.

## Longitudinal results

Each cell gives the previous policy followed by the revised one, in seconds.

| Traffic | Response | Time stopped | Time to finish |
| --- | ---: | ---: | ---: |
| Original departure | 9.50 → 1.95 | 19.45 → 11.85 | 40.80 → 40.55 |
| Early start | 11.65 → 1.90 | 14.50 → 5.10 | 36.05 → 32.55 |
| Slow leader | 14.40 → 1.90 | 20.25 → 7.35 | 41.55 → 38.30 |
| Stop and restart | 13.60 → 1.90 | 17.35 → 5.55 | 38.80 → 34.80 |
| Later start | 8.60 → 1.95 | 17.25 → 10.60 | 38.55 → 34.30 |
| Reserved stop and restart | 13.45 → 2.05 | 18.25 → 6.85 | 39.55 → 35.30 |

Across six pairs, mean time stopped fell from 17.84 to 7.88 s. Mean
completion time fell from 39.22 to 35.97 s. Starting earlier also meant
spending longer behind a slower vehicle. In the original case a 7.60 s
reduction in time stopped saved only 0.25 s at the finish. Mean cumulative
speed loss before the 30 m mark rose from 0.03 to 2.64 m/s. The speed trace
shows repeated deceleration even on the original constant-speed section.
The smallest swept gap across these six drives fell from 7.055 to 5.389 m.

## Crossings

All five far-lane targets received a new ID with the previous tracker.
The revised tracker recovered all five on the first returning observation.
Both policies waited throughout the gaps. The reserved moving vehicle
regained its ID after 4.75 s. At 20 Hz the longest gap left 33 frames
with no active far-lane track, even with identity memory enabled.

| Vehicle behind the bus | Detection gap, previous / revised (s) | Finish, previous / revised (s) |
| --- | ---: | ---: |
| Stationary | 4.15 / 4.15 | Both held at 45 s |
| Moving, left | 4.20 / 4.15 | 37.90 / 35.80 |
| Moving, right | 4.60 / 4.60 | 35.55 / 35.55 |
| Bus pauses | 5.60 / 5.60 | 37.55 / 39.65 |
| Reserved crossing | 4.85 / 4.75 | 35.80 / 35.80 |

In the stopped-bus trial both policies resumed following at 16.20 s.
At 21.35 s the revised run had two bus-sized tracks in a lane occupied
by one bus. The extra track triggered a 0.20 s veto, followed by a stop.
The original and revised drives took 37.55 and 39.65 s. A similar extra
track appeared in the previous policy's left crossing, where the finish
times were 37.90 and 35.80 s. These differences cannot be attributed to
identity recovery alone. The two late re-entry runs took 34.20 s each,
with minimum gaps of 0.870 m and 0.775 m.

## Run checks

The final CARLA 0.9.16 run contained 24 drives, 18,062 steps and 30 saved
RGB/LiDAR pairs. The actor scripts matched on all 8,794 shared ticks.
The task reduced the requested acceleration on 190 steps with a positive
speed limit. Each arm finished 11 of 12 drives. The stationary crossing
remained blocked at 45 s. No drive finished by the 24 s target. Neither
arm logged swept overlaps, collision sensor events or boundary violations.
Only two pairs were withheld from the pilot. These are individual
observations on one test surface, with no estimate of run-to-run variance.

## Limits

This test assumes known lane geometry, bus size and short straight motion
of other actors. An unseen turn, acceleration or replacement by a similar
vehicle can break association. Conservative unresolved holds can also cost
a mission. The longitudinal policy still waits for a stationary neighbour
to move. The experiment does not test a policy that passes a parked vehicle.
The results concern a slow simulation with scripted participants only.
