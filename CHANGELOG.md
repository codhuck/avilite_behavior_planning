# Changelog

## Unreleased

### CARLA sensor checks

- Compare seven two-lane encounters using reference observations and
  synchronized LiDAR and camera frames at two target speeds.
- Exclude returns inside the rotated ego footprint in the test-course
  detector and log the number of rejected and external points separately.

### Town10 control comparison

- Compensate for engine braking during the Audi A2 downshift from third to
  second in the 10 Hz CARLA runner.
- Check the projected footprint of vehicles turning into the ego lane on
  Town10 diversions before they align with the lane.
- Select baseline or urban speed control in the CARLA runner and record the
  controller and stop envelope for each run.
- Keep map-owned lanes when copying plans during a switch on AVLite 0.6.7.

### BasicSim review

- Run the urban replay and drive-to-parking check with `python tools/review.py`.
- Open parking, road and race examples in isolated AVLite profiles.
- Show planner changes in the parking view and check both speed readings at handover.
- Start braking earlier in the two-STOP example and check peak acceleration and deceleration.
- Restore the original Town10 lane sequence when reopening detours on AVLite 0.6.7.
- Build a compact source archive with `tools/build_community_release.py --review`.

### Behavior-choice scenarios

- Add a fixed matrix for bus bypass, pedestrian interruption, parking-bay
  occupancy, pull-out into traffic, planner readiness and observation loss.
- Run the same behavior task through BasicSim or a dedicated CARLA dynamics
  adapter, with incremental telemetry, explicit criteria and source hashes.
- Keep synthetic actor observations and injected readiness faults separate from
  sensor inference and measured neural-model latency.

### Rule behavior baseline

- Add an opt-in task for follow, wait, yield, bypass and selected parking through
  the existing MissionSkills and TaskRunner interfaces. Require standstill and
  acknowledged cancellation before replacing a skill; retain interrupted intent.
- Expose readiness, feasibility, refusal reasons and tree traces. Add observation
  freshness holds, request/ownership checks and an explicit cancellation API.
- Check native BasicSim driving and three parking types with body-level outcomes.
- Share accepted-overtake feedback between coordinator and dispatcher pipelines.
- Prevent BasicSim heading drift while braking at standstill and use per-skill
  clearance settings and terminal braking for finite route actions.

### Urban route recourse

- Add a stopped route-selection task with asynchronous categorical diffusion,
  observation freshness checks, current-state proposal validation and explicit
  rule fallback through the existing planning coordinator.
- Add Town10 direct/detour fixtures, a matched classifier, bounded waiting and
  loss-of-observation cases. The urban model uses separate features and synthetic
  routing-cost supervision; it is not a retrained parking checkpoint.

### Moving stress tests

- Added opt-in CARLA and BasicSim road-speed stress runners with ten vehicles and
  four walkers, source snapshots and retained failure outcomes.
- Separate route completion, acceleration-limit compliance, conservative contact
  flags, sensor-confirmed contacts and invalid actor geometry in the reports.
- Recorded 48 CARLA and 24 BasicSim episodes. The current moving task fails the
  high-speed criteria; installed profile speed limits remain unchanged.


### Moving maneuver handover

- Add absolute-time maneuver contracts with moving-state continuity, freshness,
  swept dynamic occupancy and kinematic checks.
- Run bounded geometric lane-transition search in an owned subprocess; preserve
  steering state at handover and cancel stale/conflicting results through task hooks.
- Add native AVLite corridor trials for lane closures, slower and crossing rivals,
  pedestrians and observation loss, with per-run outcomes and reproducible source archives.


### Mission suffix planning

- Add unlabelled shared-outcome fitting, categorical sequence diffusion and a
  matched autoregressive model for task-level planning.
- Evaluate report-conditioned recourse without access to hidden test conditions;
  retain the promised backup during suffix repair and check its model-value bound.
- Integrate with the existing adaptive task runner and physical shuttle skills,
  including visibility-aware inspection masks, recorded ablations and all seeds.


### Computation and motion scheduling

- Add physical crossing-traffic scenarios, a current-track yield/resume guard
  and frame-matched live CARLA recordings. Allow an opt-in parking speed profile
  while preserving the legacy default and existing geometric guards.

- Add right-censored remaining-time fitting, observed-progress forecasts and an
  execution-clock ablation. Compare shared survival guidance in diffusion, a
  classifier and direct enumeration on new CARLA layouts and hidden actuation
  changes. Record monitoring separately from motion control.

- Add a paired BasicSim/CARLA benchmark with frozen model and rule comparisons,
  randomized bay geometry, delayed results, changed obstacles and deadline stress.
  Preserve every failure, record selection latency and handover snapshot age, and report
  paired success differences with layout-level uncertainty.
  Add figures reproducible from saved evidence and flush CARLA sensor registration
  and actor removal before consecutive runs.

- Add paired frozen-model experiments using CARLA physics through the AVLite
  executor, with occupied parking and injected search-delay cases. Transport
  rear-axle geometry with asynchronous parking paths and reject mismatched
  references at worker receipt and handover.

- Refine categorical diffusion with conditional-distribution supervision,
  terminal-prior training, validation-based decision selection and posterior-mean
  inference. Cache shared scene encoding for both diffusion and direct baselines.
  Include prospective data, all training seeds and stronger classifier comparisons.

- Add a fresh-geometry completion protocol, audited action groups, a three-member
  NumPy completion ensemble and paired evaluation against single-model baselines.
  Record model disagreement and stop on inference-cap overruns.

- Add full-action completion supervision, guided categorical reverse sampling
  and validation-calibrated inference budgets. Short schedules use collapsed
  transitions to clean actions; expired decisions stop instead of using stale
  deadline estimates. These remain experimental parking modes.
- Run parking search in a separate process while AVLite advances the approach;
  validate the returned maneuver before a stopped handover.
- Add an optional trained categorical diffusion scheduler for parking candidate,
  search effort, approach speed and move/wait selection. Runtime uses NumPy.
- Include frozen training inputs, checkpoints, a matched classifier baseline
  and reproducible native BasicSim comparisons. See the
  [diffusion validation report](docs/validation/diffusion-behavior-20261205.md)
  for measured results and current limitations.

### Repository maintenance

- Separate user guides, API documentation, research notes and validation reports.
- Document mission/scenario modules and contribution conventions.
- Preserve existing root exports and document explicit imports for experimental APIs.
- Add type annotations to mission execution and task-selection interfaces.
- Remove development-machine paths from reference profiles; keep generators as
  the supported way to resolve installation-specific paths.
- Archive the old sensor-development instructions and replace them with the
  standalone detector setup and data contract.
- Check local documentation links, CLI paths and root export declarations in CI.
- Build source archives from explicit directories, omit local outputs, and
  normalize archive metadata for reproducible hashes.

These maintenance changes keep existing profile class names and root imports.
They do not change the supported executor matrix or establish new CARLA or
real-road validation. See [executor compatibility](docs/executor-compatibility.md)
and the [maintenance checks](docs/validation/repository-20261201.md).
