# Behavior-plan repair during execution

This experiment repairs a sequence of maneuver parameters while AVLite continues
to drive. It extends the one-shot [moving handover](moving-handover.md) experiment
to a complete route with a common destination and repeated repair requests.
It is an opt-in research task, not the default urban or racing profile.

## What changes

The surveyed route has four decisions: when to leave a blocked lane, passing
speed, where to return, and which downstream exit to use. Each decision has
three choices. All exits lead to the same destination. The model is a small
categorical diffusion network over these four slots, not a trajectory diffusion
model or an unrestricted task-language planner.

For example, returning later can avoid a vehicle but leave insufficient space
for the original exit. The compiler reports that downstream conflict. Repair
can then preserve the new return and change the exit, rather than repeatedly
resampling the whole sequence.

```mermaid
flowchart LR
    A[Measured state and observed tracks] --> B[Check remaining plan]
    B --> C[Select repair scope]
    C --> D[Masked diffusion proposals]
    D --> E[Compile and check continuation]
    E -->|Conflict identifies another maneuver| C
    E --> F[Recheck at handover]
    F --> G[Same AVLite controller]
```

The worker receives an immutable snapshot. It cannot write to the executor or
the simulator. Its motion reference preserves the committed prefix, including
timestamps. Geometry of an already entered lane change or exit cannot change.
Downstream timing may change, subject to acceleration and curvature checks.

The executor is the only writer of the active behavior/reference pair. Before
installation it checks the request generation, plan version, measured pose and
speed, observation freshness, remaining time, motion limits and the complete
continuation against newly observed tracks. A rejected result leaves the old
reference in place. A near-horizon guard can interrupt execution and brake.
After an observation dropout, a stopped vehicle may reconnect to the surveyed
path; that new connector is checked before resuming.

Outcomes distinguish a detected conflict, unknown observations, exhausted search
and expired computation. Exhausting the 81-element domain does not prove that
the real driving problem is infeasible.

## Models and comparisons

`RepairModel` runs in NumPy and loads NPZ tensors without pickle. Training uses
PyTorch. Uniform categorical corruption and the categorical reverse posterior
implement D3PM sampling. Unmasked slots are clamped at every denoising step.
A separate head proposes current-action, dependency or full repair scope.

The supplied checkpoints use 96 training contexts, 24 validation contexts and
24 held-out contexts with disjoint bus-position ranges. Three training seeds
are provided for both diffusion and an equally sized autoregressive network.
Targets come from finite search under observed constant-velocity geometry;
they are **not** physical outcome labels or demonstrations from a driving expert.
Contexts with no valid finite candidate remain in the evaluation records.

The runtime also provides full enumeration, edit-ordered incremental search,
current-action repair and dependency-scope repair. All methods share the
compiler, checker and deadline. Learned proposals can receive up to two rounds
of compiler/checker feedback under that same deadline; this is also available
to the autoregressive baseline. `feedback_rounds=0` in `solve_repair` disables it.

`adaptive` selects a denoising/sample budget from validation-set calibration.
Calibration covers the initial batch; feedback checks consume the remaining
runtime budget. These measurements are machine-dependent, empirical estimates,
not a worst-case execution-time guarantee. Recalibrate on a different machine.

## Run

Run these commands from the plugin directory, using Python with AVLite and its
dependencies installed. CARLA is optional. The trial runner creates a fresh
output directory and will not overwrite existing trials.

```bash
OPENBLAS_NUM_THREADS=1 python tools/check_plan_repair.py \
  --output /tmp/repair-diffusion \
  --policies diffusion --model models/plan_repair/diffusion-72.npz \
  --cases clear bus_return closing_gap exit_blocked pedestrian dropout coupled \
  --seeds 101 102

OPENBLAS_NUM_THREADS=1 python tools/check_plan_repair.py \
  --output /tmp/repair-baselines \
  --policies full incremental current dependency \
  --cases clear bus_return closing_gap exit_blocked pedestrian dropout coupled \
  --seeds 101 102
```

Use `--policies ar --model models/plan_repair/ar-72.npz` for the matched AR model.
For adaptive diffusion, pass `--policies adaptive` and a matching
`--calibration models/plan_repair/diffusion-72-calibration.json`.
Seed 72 was selected by validation loss, not by held-out results.

For CARLA, add `--backend carla`. A compatible server must already be listening
on `127.0.0.1:2000`. The runner requires an empty world, generates a physical
test surface, spawns only its own actors and restores the prior map/settings.
The test road is a surveyed polygon on that surface, not a Town intersection
with traffic-rule semantics. Ego and other vehicles use CARLA physics; no pose
or velocity overrides are used during an episode. The fixture uses Audi A2
vehicles, including the stationary obstacle called `bus` by the abstract task.

Both backends run `PlanningSyncExecuter`, `PlanRepairTask` and the persistent
`RepairReferenceController` (derived from `MovingReferenceController`). Braking
tracks the retained path geometrically, including on bends. BasicSim is AVLite's bicycle-model simulator.
Neither backend teleports ego along the generated path. The fixtures provide
current, range-limited simulator tracks; they do not test camera perception.

Each trial records poses, velocities, actors, repairs, handover decisions,
contacts, boundary checks, peak measured accelerations and goal completion.
`passed` requires the goal within one metre, speed below 0.2 m/s, no contacts or
boundary crossings, and longitudinal/lateral acceleration below 4.5 m/s².
Failed runs are retained. Source archives include the plugin and AVLite core.

## Reproduce training

```bash
OPENBLAS_NUM_THREADS=1 python tools/collect_plan_repair.py \
  --output /tmp/repair-data --counts 96 24 24

# Use an environment with PyTorch for this command.
python tools/train_plan_repair.py --data /tmp/repair-data/data.npz \
  --output /tmp/repair-models --epochs 150 --seeds 71 72 73

OPENBLAS_NUM_THREADS=1 python tools/evaluate_plan_repair.py \
  --mode calibrate --models /tmp/repair-models \
  --output /tmp/repair-calibration --count 24

OPENBLAS_NUM_THREADS=1 python tools/evaluate_plan_repair.py \
  --mode evaluate --models /tmp/repair-models \
  --output /tmp/repair-heldout --count 24
```

Training reads only training and validation arrays. Evaluation rotates method
order on paired held-out contexts. Its geometric-validity metric must not be
reported as closed-loop mission completion. Compare physical trials separately.

## Limits

- Four fixed slots and three parameters per slot; no arbitrary sequence length,
  topology discovery or high-speed urban driving claim. Nominal cruise is 8 m/s.
- Forecasts assume observed constant velocity. Unseen actors and sudden behavior
  changes can invalidate a checked trajectory.
- The braking trigger is a short-horizon guard, not a certified emergency-stop
  reachable-set computation. CARLA actuation must pass measured limits separately.
- Worker computation overlaps native simulation ticks. Handover validation runs
  on the synchronous executor thread and temporarily pauses ticking; its duration
  is recorded separately. This is not a hard real-time implementation.
- A thread supports cooperative cancellation, not isolation from a hung native
  library. No model result bypasses the executor checks.
- The current measurements do not establish diffusion's superiority over AR or
  a new state-of-the-art planning method.

See the [dated validation report](validation/plan-repair-20261207.md) for results
and unresolved failures.
