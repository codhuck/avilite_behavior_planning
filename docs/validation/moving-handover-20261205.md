# Moving maneuver handover: integration results

The final series contains 108 native AVLite BasicSim episodes: six cases, three
placement seeds (101–103), three initial speeds (6, 8 and 10 m/s), and two search
efforts. All 108 plans were accepted while the vehicle was moving. Sixty maneuvers
completed; 48 ended in controlled stops. No physical contacts or boundary violations
were recorded, including the motion after cancellation. Stops are failed maneuvers,
not successful missions.

| Case | Episodes | Completed | Stopped before completion | Stop reason |
| --- | ---: | ---: | ---: | --- |
| Clear corridor | 18 | 18 | 0 | — |
| Downstream lane closure | 18 | 18 | 0 | — |
| Slower rival | 18 | 18 | 0 | — |
| Rival closes the passing gap | 18 | 0 | 18 | Predicted conflict |
| Crossing pedestrian | 18 | 6 | 12 | Predicted conflict |
| Observations stop arriving | 18 | 0 | 18 | Stale observation |

A second series tightened the acceptance window to 0.15 seconds by setting
`--lead 0.3`. All six results arrived too late and were rejected with
`missed_window`. The car stopped without contact or a boundary violation. These
were natural subprocess/search runtimes; no artificial solver delay was injected.
The outcome of this diagnostic is host-dependent.

## What was exercised

The world advances through `PlanningSyncExecuter`, `PlanningBasicSim` and actual
directional Ackermann commands. A separate process searches timed lane transitions
while the vehicle continues its approach. Acceptance checks absolute timestamps,
physical state continuity, observation freshness, swept vehicle/actor geometry and
motion limits. Execution rechecks the remaining plan against new observations.
The controller and its steering state persist across handover.

The largest reference-position error during accepted-plan execution was 0.0127 m
(rounded upward); the maximum steering rate was 0.6 rad/s. These are kinematic
BasicSim results with exact state observations, not estimates of CARLA or physical
tracking accuracy. After cancellation there is braking, but no recovery or
automatic resumption of the mission.

![Executed trajectories for the first declared seed and middle speed](moving-handover-20261205.png)

The figure uses seed 101, 8 m/s and coarse search, selected by protocol order rather
than outcome. Green marks handover; red marks braking, including braking at normal
completion. Gray boxes show actors at that instant. Solid horizontal lines bound
the tested drivable corridor; the dashed line separates the two target lane centers.
Actor positions are not their full time histories. A printable version is available
as [PDF](moving-handover-20261205.pdf).

## Reproduction and audit

From the plugin checkout in an AVLite environment, use new output directories:

```bash
python tools/check_moving_maneuvers.py --output logs/moving-contract-final \
  --seeds 101 102 103 --speeds 6 8 10 --efforts coarse full
python tools/check_moving_maneuvers.py --output logs/moving-short-window-final \
  --cases clear --seeds 101 --speeds 6 8 10 --efforts coarse full --lead 0.3
python tools/summarize_moving_maneuvers.py \
  --input logs/moving-contract-final --short-window logs/moving-short-window-final \
  --output logs/moving-audit.json
```

The recorded final runs are under `~/avlite/logs/` with these directory
names. Each directory contains a protocol, source archive, raw episode traces and
a complete summary. Both plugin and AVLite core source hashes remained unchanged
during each series. The [audit JSON](moving-handover-20261205.json) records counts,
raw-file SHA-256 hashes and local archive locations. The summarizer checks episode
counts, duplicate identities, terminal outcomes and agreement with raw records.

The final series ran without a concurrent test suite. An earlier development
series (`moving-contract-validation-v1`) is retained separately and is not pooled
with these results. The full standalone suite passed **605 tests**. After the final
runner adjustments, the moving contract/runtime subset passed **29 tests**. A reset
regression test checks that a subsequent request releases the previous braking
latch and receives a new generation identifier.

## Limits

This is one straight corridor with three actor-placement perturbations, not three
independent maps. Actor motion is scripted and piecewise; the planner sees current
geometric tracks and extrapolates constant velocity, without future script access.
Unknown or changing actor motion is not covered by a formal safety guarantee.
Stopping on conflict can be excessively conservative; the 48 incomplete episodes
are evidence of the remaining recovery problem.

The trajectory generator is a finite geometric search, not diffusion or MPC. This
series validates moving execution contracts needed by the research plan; it does
not demonstrate a diffusion advantage, CARLA transfer, high-speed A2RL racing,
camera/LiDAR perception or PIX Robo-EV readiness. The parking diffusion model was
not repurposed for this domain. The [implementation status](../research/think-in-motion.md)
lists the remaining model, recovery and transfer experiments.
