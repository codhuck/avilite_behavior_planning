# Paired behavior outcomes in BasicSim

This pilot implements the first data-collection check in the
[behavior transition study](behavior-transition-study.md). It is not a learned
selector or a CARLA snapshot mechanism.

## Run

From the plugin checkout, using the AVLite Python environment:

```bash
MPLBACKEND=Agg python tools/check_behavior_counterfactuals.py --output logs/behavior-pairs
python tools/summarize_behavior_counterfactuals.py logs/behavior-pairs --output logs/behavior-pairs-export
```

Both output directories must be new. The runner uses one CPU child at a time,
does not use a GPU, and saves each outcome before proceeding. The fixed grid has
18 cases: three bus departure times, three oncoming-vehicle starting positions
and two preparation conditions. Each of two interventions is repeated twice.
Repeated continuations validate the mechanism; they do not increase the number
of independent training examples. `--cases` selects declared case names for a
diagnostic run and records that subset in the manifest.

The follow-up transition suite uses a separate output directory:

```bash
MPLBACKEND=Agg python tools/check_behavior_counterfactuals.py --suite transitions --output logs/behavior-transitions
python tools/summarize_behavior_counterfactuals.py logs/behavior-transitions --output logs/behavior-transitions-export
```

It declares 20 cases, two interventions and two exact repeats (80 physical runs,
40 distinct outcomes). Eight cases cross stopped/continuous bypass completion
with scripted/reactive bus motion at two oncoming starting positions. Twelve
cases begin with a moving FOLLOW skill and cross two ego target speeds, three
oncoming positions and ready/preparing bypass. These are variations of the same
synthetic bus family, not 20 independent scenario families.

To evaluate the optional recovery adapter on the same declared conditions:

```bash
MPLBACKEND=Agg python tools/check_behavior_counterfactuals.py --suite transitions --timed-clearance --rejoin --output logs/behavior-recovery-grid
```

`--timed-clearance` aligns route assessment and velocity-stage occupancy;
`--rejoin` adds stopped replacement with a validated return-to-route proposal.
The latter requires the former. Both are saved in every case's metadata. Run
timed clearance alone separately when measuring the contribution of recovery.
The [interrupted bypass check](../rule-behavior.md#interrupted-bypass-recovery)
also compares both options after a legacy prefix has already entered the
opposing lane. It does not replace or relabel the original failed records.

## Checkpoint mechanism

On Linux, the runner creates a fixture and advances it to an active WAIT skill
at one simulation second. It then forks the single-threaded process separately
for each intervention and repeat. The parent stays paused throughout. Memory
copy-on-write preserves the complete object graph, including controller state,
planner buffers, task ownership, callback bindings and pending requests. Python's
global RNG is explicitly restored after its automatic post-fork reseeding;
NumPy's state is restored as well.

The runner refuses to fork a process with multiple OS threads. This mechanism
is restricted to the synthetic in-process BasicSim fixture. It must not be used
with a live CARLA client, background workers or external simulator state.

`checkpoint.json` is an audit projection, not the full snapshot. The full
snapshot exists only in process memory. The checks compare child checkpoint
hashes, RNG states and input features, verify that the parent is unchanged, and
require exact equality of complete repeated outcome/telemetry records. This
demonstrates repeatability for the tested continuation; it is not a portable
checkpoint file or a proof about all possible future interventions.

In the moving cases, a short surveyed approach runs for 1.5 simulation seconds
before the fork. Both interventions inherit its live controller and nonzero
velocity. The full candidate route is made available after the fork, while
the installed approach remains unchanged. Cancellation and stopping take place
through the ordinary task protocol, rather than resetting the vehicle to rest.

## Interventions and continuation

- `wait_for_bus`: hold until current observations show that the bus has started
  moving, then continue through the ordinary rule policy.
- `request_bypass`: request the bypass preparation, wait if it is unavailable
  or currently infeasible, and otherwise execute the normal rule policy. Once
  started, its usual commitment is preserved. If the obstruction has already
  cleared, ordinary route following is permitted instead.

These are two **closed-loop intent policies**, not forced immediate commands.
Both retain observation freshness, mandatory yielding, standstill cancellation,
fresh start validation and the same controller. Both target the same route
endpoint. Waiting does not receive credit for a shorter, different task.

The bus moves forward after a scripted departure time; its position is
continuous but the velocity changes instantaneously. The oncoming car follows
a fixed kinematic script. Observations are current simulator tracks. This pilot
does not exercise camera inference, reactive traffic, human behavior or realistic
acceleration of the bus. The corridor explicitly permits the configured bypass;
boundary/contact checks do not certify general traffic-law compliance.

In the transition suite, `reactive_bus` instead uses bounded acceleration
(1.2 m/s²) and braking (3 m/s²) toward the declared speed. If ego is ahead in
the same lane, a two-metre clearance and 1.5-second gap rule reduce the target
speed using only the current ego pose. This is a simple following model, not
Traffic Manager or a validated human-driver model. Oncoming traffic remains
scripted. `continuous_bypass` installs a single bypass-plus-follow path before
execution; changing phase does not replace its planner or controller. Both
options are recorded separately to avoid attributing a traffic-model effect
to the execution change.

Preparation is a synthetic unavailable interval of zero or four simulation
seconds after a request. A ready/not-ready flag is observable. The actual future
completion time and bus departure schedule are not model inputs. No background
trajectory computation is measured. Planning runs at a fixed 0.2 s interval;
perception, control, physics and contact checks use 0.05 s. This rate is common
to both alternatives and stays within the observation-age limit.

## Evidence and data boundary

Each case stores the shared checkpoint, four full continuations, comparison
checks and a compact result. The manifest records parameters and source hashes.
Wall-clock child timeouts and exceptions are retained as invalid experiments;
they must not be relabeled as failed driving choices.

The exporter refuses incomplete grids or failed checkpoint checks. It writes
one row per case/intervention, with distinct `features`, `intervention`,
`targets`, `split_group` and provenance fields. Train only on the explicitly
listed features. Case names, manifests and scenario parameters contain hidden
future settings and must never become predictors.

All exported rows are marked `pilot_only`. Grouping keeps variants of the same
traffic layout together. This small grid is not a train/validation/test benchmark:
it contains only three traffic layouts and six initial feature states. Different
hidden departure times can have identical observable inputs. Per-run best actions
are therefore hindsight labels, not necessarily choices an online model can infer.
An eventual model must predict outcomes under that uncertainty, not memorize
the hidden schedule.

The transition suite also varies an execution configuration that the compact
feature vector does not encode. Its factorial controls are for diagnosing the
baseline, not for fitting a model across different skill contracts. Conflicting
hindsight labels across those controls need not indicate hidden-traffic
uncertainty. Fix the deployed contract or encode its observable capabilities
before assembling training data. Neither suite has an independent test split.

`safe_completion` means completion within the declared horizon with no detected
swept-body contact or permitted-area departure. Raw failure types are retained.
The hindsight winner is the faster successful alternative; differences of one
physics tick or less are ties. Neither successful alternatives nor ties are
dropped. If neither alternative completes safely, the winner is undefined.

Every transition-suite outcome observes five further simulation seconds after
completion, or until a collision occurs. `elapsed` measures time to the original
completion/termination; `observation_elapsed` includes this guard interval.
`post_completion_collision` records a later contact and invalidates
`safe_completion`. The report separates moving checkpoints and each traffic/
execution combination. Readiness pairs must share that entire contract.

## Gate before learning

The report compares ready and preparing variants of the same scene, checks that
the wait outcome stays unchanged, and counts strict reversals of the preferred
intent. A reversal is diagnostic evidence that transition conditions affect
the choice, not proof of a learned advantage. Absence of reversals also matters.

Before training a general selector, add diverse observable states, checkpoints
during a moving maneuver and independent scenario families. Verify that a simple
projection baseline does not already explain the effect. Keep these development
cases separate from the eventual held-out evaluation and preserve unfavorable
results from every declared grid.
