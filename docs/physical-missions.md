# Physical mission recovery

This experiment starts after a failed drop-off attempt. The vehicle must choose
another permitted stop, drop off the passenger and park before a deadline. A
blocked stop may share an access road with another stop or parking area. The
planner uses reports from completed attempts to reconsider the whole mission.

Unlike the earlier [adaptive-mission experiment](adaptive-missions.md), training
examples here come from driving the vehicle through AVLite's BasicSim physics.
The backend uses `PlanningSyncExecuter`, `PlanningBasicSim`, `ParkingController`
and native tasks. It does not run a second, external vehicle simulator.

## Run

Activate the AVLite Python environment and run from the plugin directory:

```bash
python tools/check_mission_recovery.py \
  --episodes 8 --regime both --budgets 75 100 130 --extensions \
  --output logs/physical-mission-study
```

The output directory must be new. Eight episodes per layout is the smallest
balanced pilot. Larger multiples of eight repeat the failure-pattern counts;
they do not add new kinds of failure. The full command collects 192 physical
training branches and evaluates 480 complete missions, then runs the early
decision and passenger-response checks. It runs without a GUI or CARLA server.

To refit and evaluate from saved physical training branches:

```bash
python tools/check_mission_recovery.py \
  --training logs/physical-mission-study \
  --episodes 8 --regime both --budgets 75 100 130 --extensions \
  --output logs/physical-mission-repeat
```

This replays every training checkpoint and checks its identity against the
requested world configuration before using the saved branches. It does not
replay all six saved continuations. Use the first command after changing motion,
observation or completion logic.

`--regime correlated` or `independent` runs one arm. With one arm, `--training`
must name that arm's `training.json`, rather than its parent directory.

## World and observations

The surveyed layout has stops A, B and C, a shared approach G, and parking areas
N and F. Travel is one-way. C lies beyond the approach to N: completing a drop-off
at C can make an N-only parking contract impossible. An occupied A creates the
initial failure. The vehicle stops and observes the area before recovery begins.

There are two training layouts and two evaluation layouts. They differ in
longitudinal and lateral scale, branch positions, orientation and origin. All
retain the same named roles and one-way topology. This tests transfer within a
declared layout family; it does not establish transfer to arbitrary city maps.

Occupancy is computed from simulator object geometry within 45 m: ground-truth-
derived synthetic sensing, without occlusion or measurement noise. Outside that
range the result is `unknown`. Localization is supplied by BasicSim. Hidden obstacle
schedules are kept in the backend; the planning API receives public geometry,
task state and observation reports. Camera/LiDAR perception has not been connected
to this mission backend.

Speed is limited to 2 m/s. Paths are checked against the controller's steering
limit. Service completion requires the whole vehicle inside the surveyed region,
heading error below 5 degrees, speed at most 0.02 m/s and a one-second dwell.
Physical body intersections and drivable-area containment are checked each 0.1 s
simulation tick. This is a sampled collision audit, not a continuous safety proof.
Parking in this study is forward entry into a surveyed bay. The plugin's separate
reverse/parallel parking tasks are not being trained by this experiment.

## Learning from alternative continuations

For each training world, the collector restores the initial state by replaying
the same physical prefix. A hash includes the episode, prefix telemetry, task
events, controller state and motion holds. All six branches must have the same
checkpoint hash before their outcomes can be used for training.

The branches are B→N, B→F and C→F, each immediately or after waiting 20 seconds.
C→N is rejected by the one-way geometry. Recorded labels describe observed gate
availability, completed drop-offs and completed missions. No hidden cause label
or obstacle schedule is passed to `CompletionModel.fit`.

`CompletionModel` fits a joint distribution over these outcome vectors. It also
fits nonnegative travel-time coefficients from route length, lateral displacement
and the number of drive segments. Residual travel times are retained for deadline
estimates. This is an empirical probabilistic model, not a neural network or a
causal-discovery method.

The comparison uses five policies:

| Method | Recovery estimate |
| --- | --- |
| `fixed` | Fixed order among geometrically and temporally possible branches |
| `independent` | Learned marginal success rates; other failures do not update them |
| `topology` | Public shared-resource structure, independently fitted resource priors |
| `joint_raw` | Learned joint outcome distribution |
| `joint` | Mixture of joint and topology models, selected on training layouts |

The last four use the same bounded contingent search and travel-time estimator.
The topology model sees the same training outcomes, not the hidden state of the
test world. Mixture weight is selected using leave-one-training-layout-out Brier
loss, before evaluating the two test layouts. Direct observations remain evidence
even if the training set has no matching outcome vector.
All methods exclude an approach already observed closed in the current period.
Changing the parking target cannot authorize another attempt through that same
closed approach. A later-period candidate may wait and inspect it again.

In the independent arm, resource-schedule columns are shuffled separately.
Each resource retains exactly the same marginal frequencies as the correlated
arm. A finite shuffled sample can still have accidental correlations. Time
budgets are reported separately; repeated policies and budgets on the same world
are not independent new worlds.

## Execute as an AVLite task

`RecoveryMissionTask` owns selection, execution feedback and passenger replies on
the executor's task thread. `ShuttleMissionPort` connects it to the physical skill
task in this experiment. For another backend, implement `MissionExecutionPort`:

- `layout`: surveyed geometry for the supported mission family.
- `state()`: current observed pose, simulation time and completed services.
- `start(candidate, deadline, request_id)`: dispatch a continuation without blocking.
- `poll()`: return verified completion or failure with the matching request ID.
- `cancel()`: cancel active work while retaining a motion hold.

The simulation factory used by the command can also be used directly:

```python
import importlib
import sys

sys.path.insert(0, "tools")
from _bootstrap import load_plugin

plugin = load_plugin()
physics = importlib.import_module(plugin.__name__ + ".scenarios.mission_physics")
model = plugin.CompletionModel.load("logs/physical-mission-study/correlated/model.json")
episode = physics.ShuttleEpisode(physics.ShuttleLayout("example"), 0, (("A", -1),))
with physics.ShuttleSimulation(episode) as sim:
    sim.checkpoint()
    task = plugin.RecoveryMissionTask()
    task.configure(
        sim.ex,
        model,
        physics.ShuttleMissionPort(sim),
        plugin.MissionContract(("B", "C"), ("N", "F"), sim.ex.elapsed_sim_time + 130),
    )
    sim.ex.task_runner.tasks.append(task)
    for _ in range(1350):
        sim.tick()
        if task.state in {"COMPLETE", "BLOCKED", "CANCELLED"}:
            break
    print(task.state, task.reason)
```

This example loads the checkout with `tools/_bootstrap.py`; it does not require a
GUI profile. Simply selecting the task in the GUI leaves it idle until configured.
This first backend requires the plugin's synchronous execution adapter; ROS and
threaded execution have not been validated for this mission.

Stale result IDs do not change the belief or complete a task. Disabled tasks,
world replacement, invalid clocks, deadlines and search-budget exhaustion hold
motion. Failed cancellation retains ownership of the pending request. Reset is
refused while work is pending or the vehicle is moving. Task `decisions`, `history`,
`state` and `reason` expose what happened.

## Earlier decisions and passenger replies

`find_last_recoverable` replays permitted alternatives at earlier decision points
of an observed failed mission. The physical example chooses C successfully, then
cannot reach N. Changing the parking action after C cannot satisfy that contract;
changing the earlier drop-off to B can. The result is relative to the finite
alternative set, not proof that no other manoeuvre exists.

`DecisionRiskModel` is a small logistic model fitted to these replay labels. It
is evaluated on the two held-out layouts. It is an offline/advisory experiment;
the driving task still enforces geometry directly. In this one-way example a
geometry rule can detect the same failure, so classifier accuracy is not evidence
that learning improves on that rule.

`ContractBroker` proposes alternatives when the requested mission is unlikely to
finish: another permitted stop, another parking area or a later deadline. It
searches a finite menu of deadline extensions (0, 15, 30 and 60 seconds) and keeps
Pareto-minimal changes within that menu. It estimates feasibility after the
configured reply delay, not at the instant the offer is generated.

With `negotiate=True`, the task enters `WAITING_APPROVAL` and holds the vehicle.
An application presents `task.offers` and calls:

```python
task.submit_response(offer_id, accepted=True)  # only after an explicit response
```

The task processes the response on its next tick, checks expiry and replans using
current state and observations. A declined or no-longer-feasible offer does not
change the active contract. The experiment simulates a passenger reply; it sends
no messages and does not provide a passenger UI. The intentionally naive baseline
ignores reply time in a separate test executor; it does not disable validation in
the production broker.

## Outputs and limits

Each arm saves `manifests.json`, `training.json`, `model.json` and `report.json`.
The manifests contain hidden simulator schedules for reproduction; model training
does not read them. Reports contain decisions, observation histories, physical
audits, sampled trajectories, per-budget success rates and paired intervals.
`extensions/` contains early-decision replays, the risk model, passenger-response
runs and terminal-goal changes. `sources.json` records source hashes.

Plot the saved completion counts and physical earlier-decision traces:

```bash
python tools/plot_mission_recovery.py logs/physical-mission-study \
  --output logs/physical-mission-figures
```

The figures are exported as PNG and PDF. They use recorded vehicle positions,
not screenshots from CARLA or ideal planner paths.

To render the study's hospital examples as a captioned video:

```bash
python tools/render_mission_video.py logs/physical-mission-study \
  --output logs/mission-video
```

This requires `ffmpeg` and DejaVu Sans fonts. The output is an 88-second 1080p
MP4 with Russian captions and no audio, plus preview frames and an input-hash
manifest. It compares recorded runs of early-decision alternatives, terminal-goal
changes and passenger replies. Positions are interpolated between telemetry
samples and replayed faster than simulation time. It is a telemetry visualization,
not a screen recording of CARLA or the AVLite GUI.

Read the [physical validation report](validation/physical-missions-20261130.md)
before citing results. The initial pilot did not establish an advantage over the
topology-aware baseline. New topologies, larger failure families, sensor errors,
moving traffic and a CARLA mission adapter still require separate work. Those
limitations apply to this research experiment, independently of earlier CARLA
features elsewhere in the plugin.
