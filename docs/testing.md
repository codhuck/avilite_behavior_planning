# Tests

Run commands from the plugin directory with the AVLite environment active.
Output filenames and profile names in these examples must be unused.

For a first review, run the [BasicSim walkthrough](review.md). It uses
a temporary profile directory and leaves a replay and parking history in
`logs/review-*`. The commands below are for the full development checkout.

## Unit tests and style

```bash
python -m pip install pytest ruff
python -m pytest --rootdir=.. --import-mode=importlib --tb=short -q tests
ruff check .
ruff format --check .
python tools/check_repository.py
```

Pass `--rootdir=..` explicitly: pytest resolves the root before reading ini
`addopts`. The parent root directory lets pytest import the plugin's root `__init__.py`
correctly. Short tracebacks avoid printing the entire connected lane graph
when a Town10 fixture fails. If unrelated third-party pytest plugins fail during collection, set
`PYTEST_DISABLE_PLUGIN_AUTOLOAD=1`. These tests do not require CARLA or a display.

The coordinator acceptance tests ship in this repository; they do not require
AVLite's development test tree. To check the meeting's coordination and sensor
interface requirements separately:

```bash
python -m pytest --rootdir=.. --import-mode=importlib -q \
  tests/test_planning_coordinator.py tests/test_community_runtime.py
```

These checks cover task events, stopped replacement, refusal without changing
the current stack, capability checks, and replacement of a camera/LiDAR source
while keeping the same perception and planner. The two sensor sources are test
bridges with synthetic frames and deterministic person detections; the checks
exercise the interface and fusion, not detector accuracy. Follow with the
BasicSim runs below to verify physical movement around the handover.

## BasicSim

The [rule baseline](rule-behavior.md) exercises wait/bypass/yield/resume and
three parking types through the native task runner:

```bash
python tools/check_rule_behavior.py --output logs/rule-behavior
```

The observations are synthetic. Results include physical completion, body contact,
boundary checks and action traces; they do not measure real sensor performance.

```bash
python tools/coordinator_demo.py --mode both --repeat 3 --output logs/coordination.json
python tools/check_parking.py --parking-type all --output logs/parking
```

Each coordination run drives, rejects a moving handover, brakes, switches
planners and drives again. The race fixture has two scripted rivals. Parking
covers three types with normal, mirrored, rotated, occupied, intrusion/resume
and stale-observation cases.

The coordination fixture explicitly uses even lattice sampling, so its results
do not depend on RNG state from preceding tests. This does not change installed
profile settings or establish performance over randomly sampled race episodes.

To check a generated profile through AVLite's loader and executor factory:

```bash
python tools/prepare_coordinator_profile.py --mode road \
  --output ~/.config/avlite/community-road.yaml
python tools/check_coordinator_profile.py --profile community-road \
  --output logs/road-factory.json
```

Use the same `AVLITE_CONFIG_DIR` for both commands if you override the default.
The checker verifies the loaded plugin path, runs 60 ticks and checks that the
vehicle moves. The CI workflow runs these checks against a pinned core revision.

## Declarative scenario checks

```bash
python tools/run_scenarios.py suite data/scenarios/light-and-crossing.yaml \
  data/scenarios/delayed-observations.yaml --seeds 0 1 \
  --strategies road-rules road-tree --output logs/scenario-suite
```

Use [scenario tests](scenarios.md) for replay, the intentionally blocked negative
case, observation fault semantics and adapter limitations.

## Recorded results

The [dynamic traffic experiment](dynamic-traffic.md) runs physical crossing
pedestrians and vehicles, with an independent yield/resume guard and optional
live RGB recordings. It requires an exclusively owned CARLA server.

The optional [diffusion scheduler](diffusion-behavior.md) has independent tests
for reverse-transition mathematics, model export, action masks and native
execution. Run its four computation/motion fixtures with:

```bash
python tools/check_compute_motion.py --policies joint classifier diffusion \
  --output logs/diffusion-check
```

The [diffusion validation report](validation/diffusion-behavior-20261205.md)
separates surrogate-label accuracy from complete physical rollouts.

See the [validation index](validation/README.md) for dated results and the
[20 November packaging report](validation/packaging-20261120.md) for the original
community-plugin release checks.

## CARLA and earlier experiments

CARLA runners require an idle server and the matching bridge. Some parking
runners replace the map with a test pad; read their setup instructions first.
Results depend on the recorded source revision and configuration.

- [CARLA coordination](validation/coordination-carla-validation.md)
- [Sensor perception](validation/perception.md)
- [Road and race runs](validation/road-and-race.md)
- [Sensor parking](validation/sensor-parking-validation.md)
- [Parking robustness](validation/parking-robustness-validation.md)

BasicSim results do not measure camera accuracy. The reported CARLA experiments
use static surveyed geometry and simulator ego localization; real-road operation
has not been validated.

For complete-action data auditing, ensemble fitting and fresh-geometry runs,
see [completion generalization](completion-generalization.md). The raw outcome
collection and native policy comparison are separate experiments.

## Frozen diffusion policies in CARLA

The [CARLA comparison](diffusion-carla.md) uses an exclusive local server and
replaces its map. Run it separately from unit tests and other workloads, since
worker and inference latency are measured. It uses simulator localization and
parked-object geometry, not sensor detections.

```bash
python tools/check_diffusion_carla.py --output logs/carla-diffusion
```

For paired layouts, deadline and scene-change tests, and diffusion candidate-count
comparisons, use the [computation/motion benchmark](compute-benchmark.md).
It freezes the protocol and checkpoints before calibration, retains failed
missions, and saves the source used for each series.

## Censored remaining-time forecasts

The computation tests cover timeout lower bounds, no future-frame access, the
likelihood gradient, monotone duration probabilities, reserved continuation time
and execution-clock warmup. The CARLA protocol is separate from unit tests:

```bash
python tools/check_compute_benchmark.py --survival-study --simulator carla \
  --output logs/execution-survival-check
```

It needs an otherwise unused server and replaces its map with a parking pad.
See [execution survival](execution-survival.md) for fixed splits, metrics and the
distinction between duration monitoring and actual mission repair. SciPy is
needed for fitting and likelihood analysis; the deployed predictor uses NumPy.

The [mission suffix study](mission-diffusion.md) compares task-level recourse
methods and separately checks physical service execution. Its focused tests are
in `tests/test_mission_suffix.py`.

## Moving maneuver contracts

```bash
python -m pytest --rootdir=.. --import-mode=importlib -q \
  tests/test_moving_handover.py tests/test_moving_runtime.py
python tools/check_moving_maneuvers.py --output logs/moving-check \
  --seeds 101 --speeds 8 --efforts coarse full
```

These tests cover moving-state continuity, stale identity/time rejection, swept
actor collision checks, process cancellation and native executor integration.
See [moving handover](moving-handover.md) for the complete protocol and limits.

## Urban route recourse

The separate [urban recourse experiment](urban-recourse.md) compares rules, a
classifier, fixed diffusion and adaptive diffusion through the native executor.
It includes a blocked branch, two blocked branches and an observation dropout.
A passing hold case is reported separately from a completed mission.

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest --rootdir=. \
  tests/test_urban_recourse.py tests/test_discrete_diffusion.py \
  tests/test_vehicle_actuation.py tests/test_urban_carla.py
```

For stopped action selection with route/parking handover, use the
[behavior-choice scenarios](behavior-choices.md). The fixed matrix records all
outcomes, supports selected-case reruns and has an explicit CARLA dynamics backend.
