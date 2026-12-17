# Moving maneuver handover

The opt-in moving contract accepts a timed lane-transition plan while the car is
still driving. It extends the research path beyond the stopped parking handover;
it does not change the installed road, racing or parking profiles.

## Run

From this plugin checkout in the AVLite environment:

```bash
python tools/check_moving_maneuvers.py --output logs/moving-trials \
  --seeds 101 102 103 --speeds 6 8 10 --efforts coarse full
```

The output directory must be new. The command freezes a protocol and source hashes
before execution and saves every completed episode, including failures. The
`summary.json` is marked complete only after the whole matrix finishes. Detailed
records contain poses, speeds, steering, actor bounds, worker timings, handover
checks and cancellation reasons. No profile files or CARLA server are modified.

The runner constructs native `PlanningSyncExecuter` and `PlanningBasicSim`
instances. Dynamics advance through the world bridge and directional Ackermann
commands, not through replayed positions. Physics is wall-paced while a real
search subprocess is outstanding; overruns and both clocks are recorded. Once
work finishes, simulation may advance faster. Results are integration trials,
not isolated latency measurements or evidence of real-time performance.

## Contract

`planning.moving_handover` contains simulator-independent types:

- `MotionState`: timestamp, position, heading and speed.
- `MotionObservation`: timestamp, world/frame identifiers and observed actor tracks.
- `MovingPlan`: immutable absolute-time samples plus request, generation, task,
  world/frame and latest acceptance time.
- `check_handover`: identity, freshness, present-state continuity, dynamics and
  swept geometry checks. Its result includes a rejection reason and conflict ID.

A completed plan is evaluated at the current simulation time. It is never shifted
to make an expired result look fresh. The geometric acceptance tube checks position,
heading and velocity. The full remaining trajectory is checked against drivable
geometry and the latest actor observations, independently of the search snapshot.
Swept actor/body hulls catch crossings between samples; rotation adds a conservative
sweep margin. Unknown observations are different from an observed empty scene.

The validator bounds speed, acceleration, curvature, lateral acceleration and
sampling gaps. It also rejects sample displacement inconsistent with reported
speed or heading. Current physical body geometry is included at the first sample.
The constant-velocity forecast is conditional on observed tracks; accelerating,
turning or occluded actors are not covered by a safety guarantee.

`execution.moving_worker` owns one bounded subprocess. JSON detaches requests,
results are size-limited and identities are rechecked, and cancellation reaps the
child and removes its temporary files. No processes start during import/discovery.
The finite search enumerates quintic lateral transitions in a straight corridor.
Coarse and full effort evaluate different numbers of real candidates. It is not
MPC and it is not a diffusion model.

`execution.moving_task` uses native task hooks to poll and validate results. The
controller object and steering state survive the handover; steering rate is
bounded on each tick. While computing, a braking-reserve check guards the straight
approach. During execution, current observations revalidate the remaining plan.
A stale observation, missed window, physical mismatch, newly predicted conflict,
disabled task or reset cancels owned work. The command filter enforces braking
even when the ordinary controller tick is paced out.

Cancellation holds the measured heading with bounded steering-rate correction;
it is not a proven high-speed evasive maneuver. The runner records physical
contacts and boundary violations even after cancellation. Braking is not counted
as successful completion of a lane change.

## Scenarios

| Case | Purpose |
| --- | --- |
| `clear` | Continuous handover into a clear target lane |
| `lane_closure` | Move out of a lane blocked downstream |
| `slower_rival` | Pass a slower vehicle using the adjacent corridor |
| `closing_gap` | A rival starts entering that corridor after the initial snapshot |
| `pedestrian` | A walker starts crossing after the initial snapshot |
| `stale_sensor` | Observations stop arriving after two seconds |

Speeds of 6–10 m/s test the transition away from low-speed parking. They are not
A2RL racing-speed validation. Scenario seeds perturb actor placement in one
corridor; they are not independent city maps or unseen track families. A rival
uses a declared piecewise motion policy, not a learned interactive driver.

An optional short-window diagnostic uses natural process/search time:

```bash
python tools/check_moving_maneuvers.py --output logs/moving-short-window \
  --cases clear --seeds 101 --speeds 6 8 10 --efforts coarse full --lead 0.3
```

This changes the permitted acceptance window, not a sleep injected into the
solver. Whether the result is late depends on the measured host runtime.

## Research boundary

The parking diffusion checkpoint is deliberately not reused: its features encode
parking bays, not passing gaps or racing tasks. This module provides the execution
contract needed before training an urban/racing selector. The next model needs
measured action outcomes from these domains, route-separated train/test data,
matched direct/search baselines and explicit effort/motion choices.

The current task makes one proposal and brakes on refusal; it does not implement
safe resumption, return-to-lane, pit-entry decisions, six complete urban skills,
ROS/threaded operation or physical PIX/A2RL deployment. These remain separate
steps of the [research plan](research/README.md). Tests run against the local
AVLite core do not establish compatibility with every upstream version.

See the [recorded integration results](validation/moving-handover-20261205.md).

For higher-speed physical stress tests, see [moving stress](moving-stress.md).
