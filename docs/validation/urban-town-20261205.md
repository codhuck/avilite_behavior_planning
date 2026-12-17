# Town10 urban baseline — 5 December 2026

Six urban fixtures were run twice each in native AVLite BasicSim. Eight of twelve
runs reached the goal and stopped. **None passed all declared criteria:** every
run exceeded the acceleration and braking limits. Two blocked-lane runs also
recorded a rear contact with a scripted vehicle.

This is a scene-generation and road-baseline result. The diffusion policy was
not selected. CARLA physics and camera/LiDAR perception were not tested.

## Protocol

- `Town10HD_Opt` OpenDRIVE geometry, a 154.88 m route with turns, five mapped
  crossings, one STOP sign and one traffic signal.
- Six cases × seeds 301 and 302. Cruise target 10 m/s (36 km/h); measured peak
  speed across runs was 23.73–27.38 km/h. These are not 36 km/h sustained drives.
- Ten moving vehicles per fixture; five additional pedestrians in crowd,
  occlusion and dropout cases. The occlusion case also has a parked van;
  bus and queue cases have one and four stationary vehicles respectively.
- Directed lane paths exceed the travel horizon. No traffic teleportation or
  disappearance at a lane boundary. Actors do not react to ego or other actors.
- Native `PlanningSyncExecuter` at 0.1 s, `PlanningCoordinatorTask` selecting
  `road-rules`, lane-following global planning, reference-path local planning,
  rule-based velocity planning and `BehaviorStanleyController`.
- 90 simulation seconds maximum. Completion requires reaching the endpoint
  and stopping. Other limits include zero contacts, zero rule violations,
  acceleration ≤3 m/s², braking ≤4.5 m/s² and total stopped time ≤35 s.

## Results

| Case | Runs | Goal reached | 2D ego contacts | Full passes |
| --- | ---: | ---: | ---: | ---: |
| Junction crossflow | 2 | 2 | 0 | 0 |
| Five crossing pedestrians | 2 | 2 | 0 | 0 |
| Van and synthetic occlusion | 2 | 2 | 0 | 0 |
| Stopped bus | 2 | 0 | 1 | 0 |
| Queue spillback | 2 | 0 | 1 | 0 |
| Signal and observation dropout | 2 | 2 | 0 | 0 |
| **Total** | **12** | **8** | **2** | **0** |

No red-light entry, occupied-crossing entry, STOP violation or drivable-mask
departure was recorded. This does not establish safety beyond these samples.
The eight completed runs passed the STOP line after the required dwell. The
blocked runs did not reach it.

The crowd runs recorded `crosswalk_occupied` decisions for 10.4–10.6 s. The
dropout runs recorded `sensor_dropout` for 2.0 s, then resumed and completed.
The occlusion gate is covered by the observation tests, but its unknown state
did not become the selected driving reason in these episodes: the nearer STOP
rule took priority until the crossing became visible. This is not a demonstration
of driving through an unresolved occlusion.

## Failures to address

**Motion limits.** Peak acceleration was 7.86–8.92 m/s² and peak braking was
18–20 m/s² in BasicSim. Emergency-braking overrides and control transients are
retained in the result; they were not smoothed or exempted. Physical controller
calibration needs a separate CARLA run.

**Blocked-lane recovery.** The bus and queue runs stopped after approximately
22–26 m and remained unfinished. A persistent obstruction needs mission-level
recovery and a checked alternative route or maneuver. Safe waiting alone cannot
complete these missions.

**Rear traffic.** Both seed-302 blocked runs recorded contact with `traffic_0`.
For example, the bus run's ego was stationary at 33.2 s when the following
scripted car, moving at 4.42 m/s, reached it. This is an adversarial prescribed
trajectory, not evidence that a realistic traffic driver would make that impact.
Background-to-background collisions and cooperative traffic behavior are not
validated by this runner.

![Recorded paths on Town10](urban-town-20261205.png)

The figure uses seed 301 for all six cases, with actor positions at 25 s.
“Complete” means reaching the route endpoint, not passing all criteria.
[PDF figure](urban-town-20261205.pdf) · [Machine-readable results](urban-town-20261205.json)

## Reproducibility and checks

- 48 scenario and audit tests passed, including eight new Town-map tests.
- Ruff and formatting checks passed for the new adapter, runner, plotter and tests.
- Replaying `crosswalk_crowd-301-10` with its saved layout produced the exact
  same trace hash. The replay retains the original motion-limit failures.
- Source/dependency fingerprints remained unchanged throughout the final matrix.
  A source archive, resolved layouts, manifests, traces and checksums are retained
  in `~/avlite/logs/urban-town-20261205`.
- The initial matrix process received SIGTERM during the fifth run. Its partial
  trace is preserved under an `-interrupted` directory and is excluded from the
  twelve completed trials. Remaining trials were run in smaller groups using
  the same source fingerprint. Earlier development pilots are separate.

## CARLA blocker

The server could not start because the loaded NVIDIA kernel module was
`580.178.04`, while NVML was `580.196.07`. Docker reported a driver/library
version mismatch. No reboot, module reload or driver replacement was performed.
Restoring a matching driver stack and implementing the Town-map CARLA actor
adapter remain necessary before claiming physical or sensor-based validation.

See [urban scenario instructions](../urban-town.md) for execution commands and
the distinction from the existing straight-road CARLA adapter.
