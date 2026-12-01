# Regulatory scenario checks

The shared runner now checks STOP-sign dwell as well as traffic lights,
pedestrians and route completion. The same physical trace feeds each check;
the evaluator never reads the planner's `STOP_COMPLETED` or `ARRIVED` flags.

## Run

From the plugin checkout in its Python environment:

```bash
python tools/run_scenarios.py suite \
  data/scenarios/stops-light-and-crossing.yaml \
  data/scenarios/stops-observation-faults.yaml \
  --seeds 0 1 2 --output logs/regulatory
```

This runs two strategies for each case/seed through AVLite's stack. Open
`logs/regulatory/report.html`. STOP locations appear on the route; choose an
audit event to seek to its line passage. Event labels show pass/fail and measured
versus required dwell. The preview is sampled; the audit uses every trace frame.

The fixtures share a straight 120 m road with two STOP signs, one signal, a
crosswalk, a moving pedestrian and a parked van. Pedestrian start time and speed
vary by seed. The second fixture adds observation delay and dropout; physical
actors remain present during those faults.

## STOP contract

```yaml
stop_signs:
  - id: stop-east
    hold_seconds: 1
    max_speed: 0.1
    approach_distance: 4
criteria:
  max_stop_sign_violations: 0
```

Every mapped STOP must have exactly one requirement. An explicit mapped stop-line
station is used when the existing map extractor finds one; otherwise the sign's
longitudinal station is the control line. Signs outside the route or for another
lane/direction are rejected before starting the world. This adapter does not
resolve multi-lane junction priorities.

Credit requires a continuous stopped interval with the front bumper in the
approach zone, strictly before the line. Both endpoint speeds and position change
over the interval must be within `max_speed`. A lone initial frame earns no time.
Rolling, short or distant stops do not qualify. Moving before the required hold
resets the current interval; a completed hold remains valid while approaching
the line. Retreat out of the zone or a passage consumes that credit. Each sign
has its own state.

Each passage records its interpolated simulation time, ID, longest uninterrupted
dwell, required dwell and result. The criteria count failed passages. A stopped
vehicle that never reaches a line does not produce a passage; completion and
waiting criteria must remain enabled when the test is intended to require progress.

The duration is an authored test requirement, not a claim about a jurisdiction's
traffic law. Scenario requirements do not silently configure the planner to pass.

## Negative cases and comfort

```bash
python tools/run_scenarios.py suite \
  data/scenarios/stops-strict-dwell.yaml \
  data/scenarios/stops-strict-comfort.yaml \
  --seeds 0 --output logs/regulatory-negative
```

Exit code 1 is expected with the current controller/settings:

- `stops-strict-dwell` requires two seconds; the planner's configured hold is one
  second. Both line passages fail even though the car finishes the route.
- `stops-strict-comfort` requires acceleration ≤3 m/s², deceleration ≤4 m/s² and
  absolute jerk ≤10 m/s³. The current controller exceeds these test limits.

Comfort is calculated from speed finite differences. It depends on timestep
and dynamics; it is not a calibrated passenger-comfort measurement. The current
controller's emergency-braking override causes large peaks. This update exposes
that limit rather than changing emergency braking to obtain a passing score.

Search and reduction accept the new failure types. For example:

```bash
python tools/run_scenarios.py minimize \
  logs/regulatory-negative/000-stops-strict-dwell-road-rules-seed0/manifest.json \
  --target stop_sign_violations --max-runs 8 --output logs/reduced-stop
```

The reducer may remove unrelated actors/faults, but does not relax dwell or
comfort criteria. Exact replay verifies the baseline before reduction.

## Boundaries and checks

`scenarios/stops.py` owns only the trajectory monitor. Schema, simulator adapter,
planning, control and reporting remain separate. No new executor or core data
type was added. Maps provide STOP geometry; observations are explicitly scripted.
This extension does not demonstrate camera-based sign recognition.

The [29 November validation](validation/regulatory-scenarios-20261129.md) records
positive and negative results. New physics runs in CARLA, junction handling,
comfort-aware control and sensor-recognition evaluation remain outside this
controlled BasicSim extension.
