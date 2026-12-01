# Adaptive missions

This page describes the first finite task-model API. The newer
[physical mission study](physical-missions.md) collects alternative driving
continuations, learns from their outcomes and evaluates complete missions.
Its results are separate from the abstract benchmark below.

`AdaptiveMissionTask` selects the next task from observed execution results.
After a failure it can inspect the scene, try another strategy or choose another
target. It optimizes the probability of completing **all requested goals within
the remaining simulation time**, rather than the success of the next action alone.

For example, a failed drop-off can be caused by a locally occupied bay or by a
closed access road. A second entrance sharing that road is useful in the first
case and usually useless in the second. A check can distinguish the cases, but
only if enough time remains for both drop-off and parking.

The implementation has three parts:

- `MissionModel`: a finite probability model fitted from labelled episodes.
- `ContingentTaskPlanner`: search over actions, observable outcomes and remaining time.
- `AdaptiveMissionTask`: execution through AVLite's task runner and skill adapters.

This is a categorical Bayesian model, not a neural network. The hypothesis names
and action structure are supplied by the developer. Training estimates the prior
and outcome probabilities; it does not discover causes or prove that they are causal.

## Run the checks

From the plugin checkout, with the AVLite environment active:

```bash
python tools/check_adaptive_missions.py --seeds 50 --regime correlated \
  --output logs/adaptive-correlated
python tools/check_adaptive_missions.py --seeds 50 --regime independent \
  --output logs/adaptive-independent
python tools/check_adaptive_parking.py --output logs/adaptive-parking
```

Output directories must not exist. The first two commands save `model.json` and
`report.json`: training metadata, source hashes, individual decisions, posterior
beliefs, paired results and confidence intervals. They use a task-level simulator
with the real AVLite `TaskRunner`, but no vehicle dynamics or camera model.

The third command runs the AVLite `PlanningSyncExecuter`, `PlanningBasicSim`,
controllers and parking planner. It checks forward, reverse and parallel parking,
then an occupied first target followed by a successful alternative. It records
vehicle poses, body collisions and drivable-area violations. These runs use
simulator obstacle observations and a hand-specified prior to test the adapter;
they are not measurements of learned diagnosis or camera perception.

See [the recorded results](validation/adaptive-missions-20261130.md).

## Describe a mission

Each `MissionAction` has:

| Field | Meaning |
| --- | --- |
| `name` | Unique action identifier |
| `kind` | `execute` or `inspect` |
| `duration` | Positive simulation-time budget, in seconds |
| `outcomes` | Observable reports accepted from the adapter |
| `goal` | Fact completed by a successful execution |
| `requires` | Facts that must already be completed |
| `provides` | Additional facts produced on success, such as the destination reached |
| `target`, `strategy` | Adapter-specific target and execution strategy |
| `success` | Which report completes the goal; defaults to `success` |
| `max_attempts` | Finite attempt limit; defaults to one |

Inspections update beliefs without completing goals. Use prerequisites to connect
tasks: parking near entrance B requires both successful drop-off and arrival near
B. A successful alternative for the same goal cannot be repeated. Facts accumulate;
this representation does not support deleting facts or arbitrary navigation state
transitions. Do not encode temporary occupancy or current position as permanent
facts if later actions can invalidate them.

The planner branches on possible reports, updates the shared hypothesis
distribution and evaluates the remaining goals. This lets a failure of one action
change the predicted success of other actions. It chooses inspections for their
effect on mission completion, with no separate information-gain bonus. Equal
completion probabilities are resolved by expected duration, then action order.

`duration` is a fixed cost in the search and an upper execution budget at runtime.
An early report triggers replanning with the actual remaining time. Timeouts block
execution without learning a failure cause: an adapter failing to report is not
evidence that the target is occupied. Choose budgets that cover execution and the
task scheduling interval. A report received after its deadline cannot complete a goal.

## Fit and load a model

`TrainingEpisode(hypothesis, observations)` contains pairs of action names and
observable outcomes. Labels may come from controlled training scenarios. Runtime
reports must contain only observations the deployed system can produce.

```python
from avlite.plugins.avlite_behavior_hdmap import MissionModel, TrainingEpisode

# actions and hypothesis_names describe the mission. records contains independently
# collected, labelled training episodes; never include evaluation runs here.
episodes = [
    TrainingEpisode(row["condition"], tuple(map(tuple, row["observations"]))) for row in records
]
model = MissionModel.fit(hypothesis_names, actions, episodes, smoothing=0.5)
model.save("mission-model.json")
loaded = MissionModel.load("mission-model.json")
```

Training must cover every action/hypothesis pair. The prior counts episodes,
not observations, so a long diagnostic sequence does not gain extra prior weight.
Outcome likelihoods use Dirichlet smoothing. The model assumes reports are
independent conditional on a persistent episode condition. It does not model a
road opening during execution or learn how actions change hidden conditions.

## Connect execution

`MissionSkills` supplies `start`, `poll` and `cancel`. These methods must not block
the executor or advance the simulator. `poll` returns `SkillReport(request_id,
outcome)` only after checking the requested task's completion conditions.
Optional `before_step` and `observe_sensors` hooks receive executor-owned updates.

Configure the task while the executor is paused and add it to its task runner:

```python
from avlite.plugins.avlite_behavior_hdmap import AdaptiveMissionTask, ContingentTaskPlanner

task = AdaptiveMissionTask()
task.configure(
    executer,
    ContingentTaskPlanner(model, goals=("dropoff", "park")),
    skills,  # Your MissionSkills implementation for these exact actions.
    deadline=executer.elapsed_sim_time + 180.0,
)
executer.task_runner.tasks.append(task)
```

Use `PlanningSyncExecuter` for the tested integration. The task requires public
motion holds; a plain stock executor without that API is rejected. Do not run
another mission or coordinator that owns the same planners at the same time.
Registering `AdaptiveMissionTask` in YAML alone leaves it idle: a model, goals,
deadline and matching adapter must be configured explicitly.

The planner receives neither the simulator condition nor a privileged cause label.
It only sees its current belief, completed facts, attempt counts and reports.
Adapters are the trust boundary: they must validate prerequisites and verify actual
completion. A task report should never say "success" just because a path was found.

Stale request IDs are ignored. Unknown outcomes, impossible evidence, lost ownership,
clock reversal, world replacement, disabled tasks and exhausted planning budgets
block the mission and retain a motion hold. Cancellation must relinquish control
before returning. A failed cancellation retains the pending request; `reset()` is
refused until cancellation succeeds. Inspect `state`, `reason` and `history` for
the decision trace. Terminal states hold motion until explicit reset/reconfiguration.

## Parking adapter

`ParkingMissionSkills` uses the existing `ParkingTask` and its feasibility checks.
`target` is a surveyed bay ID; `strategy` is `perpendicular_forward`,
`perpendicular_reverse` or `parallel`. The vehicle must already be stopped in the
surveyed approach area. This adapter does not drive between distant parking areas.

Inspection reports are `free`, `occupied` and `unknown`. Execution reports are
`success` and `failure`. Missing or stale occupancy never authorizes entry. The
adapter accepts configured simulator occupancy or the existing mission LiDAR
observation path; active view planning and demo spawning are rejected.

Success requires the existing planner's `PARKED` state, speed at most 0.02 m/s,
position error at most 0.2 m, heading error at most 5 degrees, and the whole body
inside the bay. These conditions are checked against both perception and the world
bridge pose. The current physical tests use BasicSim, not CARLA or a real vehicle.

## Scope

Search is exact for the specified finite model, up to `max_states` (default 50,000).
Exceeding the budget returns no partial decision. Complexity grows quickly with
actions, reports and retries; this is not a hard real-time search guarantee.
Reported completion probabilities are model estimates, not safety guarantees.

The experiment controls marginal failure frequencies while changing their
dependencies. It includes fixed order, independent probabilities, learned shared
beliefs and a planner given the generating likelihoods but not the hidden condition.
Training and evaluation use separate random namespaces. The independent control
retains the same hypothesis count, action set and training/evaluation sizes.

The results of this original experiment cover held-out random seeds from a
designed finite family. The subsequent physical study adds full missions and
new layouts within a common surveyed family. Unseen topologies, nonstationary
conditions and learned diagnoses from raw sensors remain outside these checks.
