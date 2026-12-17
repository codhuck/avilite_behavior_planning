# Computing a maneuver while approaching it

`ComputeParkingTask` runs a parking search in a separate Python process while
AVLite drives toward a surveyed initiation pose. The dispatcher chooses a bay,
a search effort and an approach speed. The completed trajectory is accepted only
at a stopped, measured pose, after checking it against the current obstacles.

This is an experimental implementation of joint motion/computation scheduling.
It covers forward approaches on a straight corridor, body-centered BasicSim
parking, and an opt-in [CARLA rear-axle experiment](diffusion-carla.md). It does not implement a general urban mission optimizer,
or moving planner handovers. A separate, opt-in
[diffusion behavior selector](diffusion-behavior.md) now supplies learned actions
at the same decision point; the rule baselines below remain available.

## Run the experiment

From the plugin checkout, in the AVLite Python environment:

```bash
python tools/check_compute_motion.py --output logs/compute-motion --repeats 2
```

The command calibrates process startup plus parking search time, then runs four
cases through `PlanningSyncExecuter`, `PlanningBasicSim`, and `ParkingController`:

- A clear bay with a feasible approach.
- Geometry where the coarse search fails but the full search finds a maneuver.
- A nearby initiation pose that is already inside the stopping distance.
- A bay that becomes occupied after the initial search snapshot.

All methods receive the same candidates, observations, collision checks and
retry mechanism. They can try another effort or bay after a failed calculation.
The comparison includes:

| Policy | Selection and motion during computation |
| --- | --- |
| `early` | Nearest feasible site, full search, maximum approach speed |
| `stop` | Same selection; brake while the search is outstanding |
| `slow` | Same selection; adjust speed using estimated remaining computation |
| `compute_only` | Choose site/effort by compute time plus maneuver cost; maximum approach speed |
| `joint` | Score site, effort and speed together; adjust speed while computing |

Every policy has the same stopping-distance guard. `compute_only` omits motion
from its ranking, not from its physical safety checks. Runtime estimation and
collision guards alone are not evidence of a new research contribution.

To test unpredicted longer computations separately:

```bash
python tools/check_compute_motion.py --output logs/compute-motion-delay \
  --injected-delay 3 --cases open coarse_failure changed_obstacle
```

The extra delay is injected **after** the real search and is recorded in every
report. It represents a delayed result, not measured additional solver work or
a harder planning problem. Calibration does not receive this future delay.
Do not pool this series with ordinary runtime results.

The output directory must not already exist. It contains `runtime.json`,
`calibration.json`, one complete trace per rollout, and `summary.json` with
source hashes, platform details and events. Each policy/episode receives a fresh
copy of the calibration; evaluation timings are not leaked to another policy.
Repeated runs rotate policy order. Cases are deterministic geometric fixtures,
not an independent-map statistical benchmark.

## Scheduling rule

Each option specifies a future initiation pose and an estimated maneuver time.
For each allowed search effort, the dispatcher estimates a 90th-percentile
completion time. It enumerates at most 24 options and 16 speeds, using a
trapezoidal speed profile to estimate the time to reach a stopped initiation pose.
Candidates inside the stopping distance are rejected.

The joint cost, in seconds, is:

```text
max(approach_time, compute_time) + maneuver_time
    + wait_weight * max(0, compute_time - approach_time)
```

The default stationary-wait weight is 0.3. An estimated finish after the mission
deadline is rejected. This is a finite-action heuristic with an explicit cost;
it is not a globally optimal solution. In particular, avoiding a stop can trade
mission time for less waiting. Baselines with identical cost ingredients are
necessary to establish whether joint selection adds anything.

`coarse` tests four Bezier shape combinations across two alignments; `full` tests
thirty across those alignments. Both use the existing parking solver and the same
curvature, footprint and goal checks. Full effort here means the full curve
search, not an unbounded Hybrid A* search or multiple CPU cores. A coarse failure
can trigger a full search or another bay. Only one worker is allowed at a time.

`RuntimeModel` uses Kaplan–Meier estimates. A timeout/cancel/crash is a censored
observation, not a fast successful search. If the requested quantile cannot be
identified, the model reports that fact and uses an explicit fallback. The model
keeps at most 4096 samples. This is an empirical runtime estimator; adaptive
cancellation may produce informative censoring, and no probabilistic safety
bound is claimed. Recalibrate after changing hardware, process startup or solver.

Selection has a 20 ms wall-time budget; exceeding it yields no decision and a
stop. Selection time and handover-validation time are logged independently.
The clock conversion is explicit: `sim_per_wall=1` means one simulation second
passes during one wall second of work. The fixture paces physics during every
outstanding job. Once work is finished it can integrate the remaining driving
and parking faster. It never advances a "compute timer" while freezing the car.
A slow host is reported through compute-phase wall/sim totals and overrun ticks.

## Integration boundary

Experimental entry points stay in their own modules:

```python
from avlite.plugins.avlite_behavior_hdmap.execution.compute_task import (
    ComputeParkingOption,
    ComputeParkingTask,
)
from avlite.plugins.avlite_behavior_hdmap.planning.computation import (
    HandoverOption,
    JointComputeScheduler,
    RuntimeModel,
)
```

Create the task as part of the executor's `tasks` list, then call `configure` with
surveyed options, a runtime model, a finite simulation deadline, a world token
and a localization frame. The integration in
[`scenarios/compute_motion.py`](../scenarios/compute_motion.py) is executable.
It uses a fresh world and does not load the user's active AVLite profile.
The task remains inactive until explicitly configured; importing it starts no
processes. Supported execution is the synchronous mission-hook path with
planning/control enabled. ROS and threaded execution have not been validated.

Before each tick, the perception adapter must call `observe` with polygons and
the observation's simulation timestamp. `None` means unknown; an empty list
means observed clear. Wrong frames, wrong world tokens, backward timestamps and
observations older than 0.3 seconds are rejected. The current test adapter uses
simulated geometry. It must not be described as camera/LiDAR validation.

The worker receives immutable JSON describing the **future** pose and a detached
obstacle snapshot. It cannot modify the executor. Request ID, generation, world,
option and effort must match before a result is considered. At handover both the
localized and physical vehicle must be stopped within the pose tolerance. The
full path is checked again for curvature, direction, continuity, bay containment,
current obstacles and drivable boundaries. Changing obstacles may therefore
invalidate a successfully computed trajectory.

A pre-command hook also checks the current footprint and remaining path, even
when ordinary replanning is paced out. This is a conservative geometric guard,
not a collision-avoidance proof for arbitrary moving objects. A world reset,
deadline, disabled tasks or stale observation cancels owned work and holds the
brake. `prepare_reset` terminates the worker and restores the previous local
planner/controller before `reset` releases ownership.

## Validation and remaining research

See [the local validation report](validation/compute-motion-20261205.md).
Tests cover cancellation, stale identities, world/frame changes, fresh-observation
requirements, stopped handover, changed obstacles and real motion during work.

A publication study still needs a stronger workload with measured variable
search runtimes, independent maps, uncertain/dynamic observations, confidence
intervals, and CARLA sensor trials. The current maneuver-time estimate is
geometric. Search-success probability is not learned; infeasibility is handled
by bounded retries. Moving initiation sets and simultaneous jobs are outside
this implementation. The optional diffusion model selects behavior and search
configuration; it does not replace the existing curve search with a generative
trajectory model.
