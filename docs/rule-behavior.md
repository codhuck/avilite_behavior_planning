# Rule-based behavior baseline

This opt-in task runs follow, wait, yield, bypass and parking actions through
AVLite. It is the reference implementation for the behavior research plan.
The existing road/race profiles keep their current behavior.

## Run the integration check

From this plugin checkout, with AVLite and the plugin requirements installed:

```bash
python tools/check_rule_behavior.py --output logs/rule-behavior
```

Choose a new output directory. The command runs a two-lane BasicSim fixture and
three approach-and-parking fixtures. It writes action transitions, per-tick
position and speed, swept-body contact/boundary flags and source hashes.
It does not read the active GUI profile, launch CARLA or download a model.

The driving fixture waits for an approaching vehicle, passes a stationary bus,
stops for a crossing pedestrian, resumes the same bypass and finishes the route.
The parking fixtures use forward perpendicular, reverse perpendicular and
parallel parking. All use AVLite's executor, planning pipeline, controller and
BasicSim dynamics. Actor observations are synthetic; these are integration
checks, not camera/LiDAR accuracy measurements.

## Selection and execution

```mermaid
flowchart LR
    O[Current observations] --> A[Skill assessments]
    A --> B[Reactive behavior tree]
    B --> T[RuleBehaviorTask]
    T --> H[Brake and acknowledge cancellation]
    H --> S[Start through TaskRunner]
    S --> P[Route pipeline or ParkingTask]
    P --> C[Controller and world bridge]
    C --> O
```

The tree checks observation freshness first, then yielding, an unfinished
maneuver, a parking request, a blocked route and ordinary route following.
If the selected action is unavailable or infeasible, it selects wait and keeps
the refusal reason. Cancellation is an explicit task request, not a competing
maneuver.

| Action | Start condition | Completion or interruption |
| --- | --- | --- |
| Follow | Fresh observations and a connected, clear route | Physical standstill within 0.8 m of the endpoint; transition to parking when requested |
| Wait | No admissible moving action or missing observations | Reconsider from new observations; never grants permission to move |
| Yield | Current yield condition | Remain stopped while the condition holds, then reconsider |
| Bypass | Blocked route, permitted bypass route and predicted clearance | By default, reach the endpoint at standstill; an explicitly configured shared route suffix can continue as follow on the same stack |
| Park | Named bay/type, fresh occupancy and a feasible parking search | At standstill within 0.2 m and 5 degrees of the goal, with the full body inside the bay |
| Cancel | Application calls `task.cancel(executer)` | Brake first; acknowledge only after both world and perception report standstill |

A yield or temporary wait preserves the bypass/parking intent. Completion
clears it. Explicit cancellation and faults require a new task to restart;
an executor reset does not silently re-arm a canceled maneuver.

`before_replan` selects an action after perception. It queues the skill while
holding the brake. `execute` starts it through AVLite's TaskRunner boundary,
including a fresh start validation. This is also the boundary required by
`ParkingTask`. Installing a replacement stack requires both reported speeds to
be at most 0.02 m/s. Disabling task scheduling still invokes the stop/cancel
hook on a supported synchronous executor.

Timeouts, stale request results, changed execution context and lost stack
ownership latch a stop. Observation loss holds the brake even when replanning
is paced. The adapter checks physical completion; a planner's success label
alone is insufficient.

## Integrating a skill

Use explicit module imports:

```python
from avlite.plugins.avlite_behavior_hdmap.execution.behavior_skills import RouteBehaviorSkills
from avlite.plugins.avlite_behavior_hdmap.execution.behavior_task import RuleBehaviorTask
from avlite.plugins.avlite_behavior_hdmap.planning.behavior_policy import BehaviorContext
```

Construct `RouteBehaviorSkills(routes, drivable, context_source, ...)`, then
pass `RuleBehaviorTask(skills)` in the executor's task list before startup.
The route keys are `"follow"` and optionally `"bypass"`; values are AVLite
`GlobalPlan` objects. `drivable` is the permitted driving polygon, not merely
all geometrically free space. The application must establish traffic permission
to use the bypass. Use the context's yield flag whenever another road user has
priority.

`context_source(executer)` supplies `BehaviorContext`: current simulation
time, observation acquisition time, health, blockage, yield and parking request.
Keep these values synchronized with the actor snapshot in the perception model.
Receiving no detections does not establish that an area was observed clear.
Future scripted events are not part of this interface.

Each `BehaviorSkills` adapter implements the existing `MissionSkills`
start/poll/cancel contract and adds:

- `context(executer)`: the current observed decision context.
- `assess(executer, action, context)`: `ActionAssessment(ready, feasible, reason)`.
- `continue_follow(executer, request)`: optional same-plan continuation, disabled
  by default. Returning true means the existing bypass has reached its shared
  follow suffix; it must not install a replacement stack.

Readiness describes whether the adapter is configured. Feasibility describes
its current proposal. Route assessments check connection, permitted area and
constant-velocity swept occupancy. Parking assessments first check the bay;
the native parking task then performs its full path search before committing
the replacement. A failed search is recorded as a blocked start.

A route action installs a `BehaviorPlanningPipeline` through
`PlannerSwitchTask`. Its stages are `HDMapBehaviorTreePlanner` (or explicit
`CruiseBehavioralPlanner` for the controlled fixture), `ReferencePathPlanner`
and `BehaviorRouteVelocityPlanner`. The last stage uses the skill's copied
clearance settings and an endpoint stop envelope. Parking delegates to the
existing `ParkingTask`, planner and directional controller.

The default total route clearance is 0.5 m. It is split between ego and obstacle
inflation in the velocity stage and used for full-body sweeps in feasibility
checks. It does not modify global planning settings. Routes are forward-only,
non-self-intersecting and limited to 5 m/s in this baseline. Crossings and
unmodelled actor acceleration remain reasons for conservative yielding.

`task.history`, `task.assessments` and `task.tree_trace` expose decisions
and refusal reasons. Request IDs are unique within a task epoch. The task
does not fabricate sensor observations or choose among unspecified routes.

## Continuing a shared route

`RouteBehaviorSkills(..., bypass_continuation_s=...)` opts into continuation at
a distance along the bypass route. The bypass must already include a follow
suffix through the common final destination, with no stop at the phase boundary.
Construction checks suffix geometry and endpoint agreement. At execution time,
both physical and perceived poses must have reached that boundary, lie within
0.25 m of follow and align within 0.1 rad. Fresh observations, no yielding or
parking request, no motion hold and unchanged stack ownership are required.

The task records `route_continuation` with `same_stack: true`, relabels the
active action and clears bypass commitment. The plan, controller, request ID
and original deadline stay unchanged. Ordinary feasibility checks continue;
the final destination still requires a physical stop. Replacing a controller
or planner still follows the stopped cancellation/start protocol.

The paired transition suite separates this option from reactive traffic. It
also observes five seconds after goal completion, so a collision just after
stopping remains a failed outcome. See the [paired pilot](research/behavior-counterfactual-pilot.md).

## Interrupted bypass recovery

Two additional options are disabled by default:

- `timed_clearance=True` uses the same time-indexed occupancy check for route
  assessment and `BehaviorTimedVelocityPlanner`. Moving tracks are no longer
  treated as stationary boxes by the velocity stage when prediction is absent.
  Each swept ego segment is compared with constant-velocity actor occupancy
  over an arrival interval: nominal travel time through a slower traversal
  (70% of nominal speed) plus 1.5 seconds for startup. Opposing traffic is a
  braking target, not a positive following-speed target.
- `allow_rejoin=True` requires `timed_clearance=True`. If the committed bypass
  is infeasible and the vehicle has stopped off its reference route, the adapter
  can propose a forward connector back to that route. Candidates join 12, 18
  or 24 metres ahead, preserve heading at both ends, limit sampled curvature
  to 0.18 m⁻¹ and speed to 1.5 m/s, and retain the original destination.

The adapter checks the whole body against the supplied permitted area and
observed actor occupancy. Perception and world poses must agree within 0.1 m
and 0.1 rad. A fresh parking request or mandatory yielding prevents recovery.
The rule selector chooses this FOLLOW proposal only when the bypass assessment
fails. It records `return_to_route`; normal stop/cancel/start validation installs
the new plan, then clears the old bypass commitment. The installed recovery
route remains fixed while running. A valid ongoing bypass is not interrupted
just because a return route exists.

These are bounded prediction assumptions, not guarantees against arbitrary
acceleration, stale tracks or a vehicle already trapped without an admissible
return. No permitted connector means continued braking with a refusal reason.
The application must supply a driving area in which the connector is allowed;
this adapter does not infer traffic permission from empty geometric space.
The recovery changes no GUI profile and has not been validated on a real car.

`cancellation_clearance=True` adds an optional admission check and requires
`timed_clearance=True`. It samples possible cancellations every 2 metres along
the next five seconds of the route. Each rollout retains curvature while braking,
allows 0.8 seconds for response, assumes 2 m/s² deceleration, and checks five
seconds of occupancy after stopping. Near the route endpoint it uses the same
terminal speed envelope as the velocity planner; measured ego speed remains
a lower bound on the initial braking speed.

The whole braking sweep and stopped body must fit the permitted area and avoid
the predicted actor occupancy. Refusal reasons distinguish `cancellation_conflict`,
`stopped_body_conflict` and `cancellation_outside_permitted_area`. This guard can
reject a route that is traversable without interruption, avoiding admission to
a position where a subsequent brake hold would intersect traffic. It does not
disable emergency braking, yielding, freshness checks or stop acknowledgement.

The guard is conservative and can introduce extra stops. Sampled route curvature
is an approximation to the retained steering command; the braking response and
constant-velocity actor assumptions must be checked for another vehicle/backend.
The finite dwell is not permission to wait indefinitely. Neither this guard nor
the recovery connector guarantees escape after unexpected actor motion.

A recovery connector from an already stopped, exposed pose uses the ordinary
motion-occupancy checks, without the additional hypothetical cancellation veto.
Otherwise a clear escape can be rejected while continued waiting leads to a
collision. This exception applies only to the explicitly validated recovery
route; freshness, yielding, permitted area and collision checks still apply.
It is not a guarantee that a second interruption of the escape will be safe.

The paired recovery check starts from three retained failure states:

```bash
MPLBACKEND=Agg python tools/check_behavior_rejoin.py --output logs/behavior-rejoin
```

It runs the legacy continuation, timed occupancy alone, and timed occupancy
with recovery twice each from identical BasicSim process snapshots. Selection
of previously failed development cases is recorded in the manifest. It is a
regression check, not an independent estimate of general driving performance.

To repeat the full BasicSim grid with cancellation checks:

```bash
python tools/check_behavior_counterfactuals.py --suite transitions \
  --timed-clearance --rejoin --cancellation-clearance --output logs/stopping-grid
```

For the retained cancellation case with CARLA ego physics, start a dedicated idle
CARLA server on port 2100, then run:

```bash
python tools/check_behavior_stopping_carla.py --port 2100 --output logs/stopping-carla
```

The latter runs two repeats with the guard off and two with it on. It creates
and restores a test map and uses kinematic NPCs and ground-truth observations.
These are sequential physics resets, not identical process snapshots or a
camera/LiDAR validation. Use a new output directory for every experiment.

### Preparing a cancellation-compatible speed

`smooth_cancellation=True` requires `cancellation_clearance=True`. Before a new
route skill starts, it checks retained-steering braking geometry along the whole
surveyed path with a 20% speed-tracking allowance. It tries the nominal speed,
then 85%, 70% and 55% of that speed. Both the route and its trajectory tracker
receive the selected cap; path geometry and the terminal stop stay unchanged.
The prepared route is cached for that route object and vehicle dimensions.

Preparation never bypasses current actor occupancy, freshness, yielding,
standstill acknowledgement or the running cancellation guard. It only makes
the nominal speed more consistent with the geometric stopping envelope. The
20% allowance is a controlled-test assumption, not a calibrated vehicle bound.
Unsupported preparation returns `no_cancellable_speed`; its nominal input is
limited to 5/1.2 m/s so the margin stays within the guard's 5 m/s domain.
Lower speed can lengthen a trip or remove an overtaking opportunity.

```bash
python tools/check_behavior_counterfactuals.py --suite transitions \
  --timed-clearance --rejoin --cancellation-clearance --smooth-cancellation \
  --output logs/stopping-speed-grid
```

The separate `dynamics` suite declares eight new conditions: two acceleration
times, two braking times and four pedestrian crossings. Scripts depend on
simulation time, not the chosen action. Only current observations reach the
policy. The road geometry is shared with the development fixture: this is an
additional stress test, not a held-out-map benchmark. Run it once without the
speed option and once with it; neither failed runs nor unexercised events count
as successful validation.

```bash
python tools/check_behavior_counterfactuals.py --suite dynamics \
  --output logs/dynamics-before
python tools/check_behavior_counterfactuals.py --suite dynamics \
  --timed-clearance --cancellation-clearance --smooth-cancellation \
  --output logs/dynamics-after
python tools/check_behavior_dynamics_carla.py --port 2100 --output logs/dynamics-carla
```

The CARLA runner uses four declared representatives, both speed variants and
fresh sequential resets. NPCs are kinematic, observations are ground truth,
and ego uses CARLA physics. It requires a dedicated idle server. Raw actor
telemetry, yield observations and five seconds after completion are retained.
See [the recorded results and unresolved failures](validation/behavior-dynamics-20261213.md).

### Checking a waiting area before entry

`admission_guard=True` requires recovery and cancellation checks and an explicit
`refuge` polygon inside the permitted driving area. The reference FOLLOW route
must be configured. This option is off by default and does not change existing
profiles. A refuge is an application-supplied area where stopping is permitted;
an apparently empty opposing lane does not automatically qualify.

Before starting a BYPASS skill, the guard samples its path every 2 m, including
the endpoint. For each pose it checks retained-steering braking, then either a
whole-body stop in the refuge or a return connector with a refuge stop. The
connector and its full remaining route must be clear because that is what the
executor installs. The start pose must already lie inside the refuge. Admission
is recalculated from current tracks; the prepared-speed cache cannot approve it.

The prediction permits observed actors to brake or accelerate at up to 2 m/s²,
holding their current heading, with a speed ceiling of at least 8 m/s. Braking
uses a 0.8 s response and 2 m/s² deceleration; waiting is checked for 5 seconds.
Traversal time uses the nominal speed and a slower 70% bound plus 1.5 s startup.
These are explicit fixture assumptions, not calibrated safety bounds. Unknown
actors, arbitrary heading changes, longer waits and slower recovery are outside
this model. The sampled check is not a formal safety certificate.

Refusals distinguish `entry_requires_refuge`, `entry_braking_conflict` and
`entry_without_wait_or_escape`. Counters and the latest result are recorded by
the scenario runner. Once a maneuver is running, the existing motion, yielding,
cancellation and recovery guards remain responsible for execution. A return
candidate is checked again before use; the admission check does not reserve it.

```bash
python tools/check_behavior_counterfactuals.py --suite dynamics \
  --rejoin --timed-clearance --cancellation-clearance --smooth-cancellation \
  --admission-guard --output logs/admission-dynamics
python tools/check_behavior_counterfactuals.py --suite transitions \
  --rejoin --timed-clearance --cancellation-clearance --smooth-cancellation \
  --admission-guard --output logs/admission-regression
python tools/check_behavior_dynamics_carla.py --compare-admission \
  --port 2100 --output logs/admission-carla
```

The CARLA comparison keeps speed preparation enabled for both variants and
changes only admission. `--cases` selects a subset of the four declared cases
when continuing interrupted experiments; use a new output directory. The policy
may wait for the obstruction instead of bypassing it. Measure lost opportunities
and completion time alongside contacts; successful waiting alone does not
establish an effective overtaking policy or a benefit from learned selection.
See [the admission results and long-wait failure](validation/behavior-admission-20261213.md).

## A conditional forward exit after a long stop

In the two-lane simulation, a short return to the original route can run straight
into the stopped bus. The optional `sustained_gap=True` experiment asks whether
the **whole surveyed bypass** can return to the original lane beyond it. It is
off by default. Use it only with a continuous bypass, smooth cancellation, the
admission guard and its prerequisites. The separate check runs only on
`entry_without_wait_or_escape` at standstill. A failed braking, motion,
localization or area check still blocks the start.

The experiment requires eight seconds of fresh, stable vehicle tracks and a
single stationary obstruction in the refuge. Track changes, stale frames,
gaps over 0.3 s and yielding reset the observation window. Repeated reads of
one frame add no time. The route must support at least 70% of the prepared
speed through the bypass. The check compares each exposed footprint against
the earliest arrival of opposing traffic. It includes observation age, two
1.5 s starts, a braking interval and five seconds stopped. Every projected
margin must be positive. A material track change during departure triggers
cancellation while the car is still in the refuge. Once exposed, the usual
yield, motion, braking and recovery checks apply.

This branch makes a narrower prediction than strict admission. The bus stays
still and opposing vehicles maintain heading with a speed ceiling of the
observed speed plus 0.5 m/s. Stability so far cannot ensure either condition
will persist. A sampled braking footprint does not verify a restart from
every possible stopped pose. The option has no access to departure times,
future actor motion or the scenario cutoff. It can attempt a pass that costs
time or still misses the cutoff. Keep it confined to simulation.

Run the two BasicSim variants in separate new directories. The suite enables
the guard prerequisites for both. Each condition runs both initial decisions
twice. For the CARLA command, reserve an idle local simulator on port 2100.

```bash
python tools/check_behavior_counterfactuals.py --suite opportunities \
  --output logs/gap-strict
python tools/check_behavior_counterfactuals.py --suite opportunities \
  --sustained-gap --output logs/gap-conditional
python tools/check_behavior_dynamics_carla.py --compare-gap --port 2100 \
  --cases long-stop slow-opponent acceleration-7 braking-13 crossing-7-0.8 crossing-12-1.6 \
  --output logs/gap-carla
```

For the previous grids add `--sustained-gap` to the BasicSim admission commands.
`admission_denials` counts strict rejections even if the optional check later
accepts. `gap_starts` counts installed skills, `max_y` measures lateral progress
in this fixture, and `continuation_events` records the transition back to
FOLLOW. A request alone does not establish that a pass occurred.
See [the comparison and failed cases](validation/behavior-gap-20261213.md).

## Scope of the baseline

Validated execution uses `PlanningSyncExecuter`; a stock `SyncExecuter`
requires the documented lifecycle hooks. Threaded/ROS execution, arbitrary
on-road traffic, learned ranking, moving handovers and CARLA validation belong
to separate checks. This baseline does not claim a learned advantage or a new
research result.

See [task coordination](task-coordination.md), [parking](parking.md) and
[executor compatibility](executor-compatibility.md) for the reused contracts.


The next integration layer is the [behavior-choice matrix](behavior-choices.md):
traffic variations, occupied bays, pull-out and injected availability faults,
with BasicSim and dedicated CARLA runners.

## Scheduling a pass against a mission deadline

This option is for the two-lane simulation. A caller can pass
`mission_deadline=80.0` to `RouteBehaviorSkills` with `sustained_gap=True`.
The deadline is an absolute simulation timestamp. The skill timeout still
belongs to the executor. The policy never receives the evaluator's cutoff,
the bus departure time or the actor scripts.

The optional `approach_route` ends at a stop on the common prefix of FOLLOW
and BYPASS. The approach must fit in the waiting refuge and pass the motion
and braking checks. Its completion triggers another decision. Only arrival
at the destination counts as mission success. Staging and scheduling can
be enabled separately for comparison.

After the forward gap check succeeds, the scheduler subtracts a nominal trip
time from the time left. The estimate uses remaining path length, the prepared
speed cap and three seconds for starting and settling. The scheduler reserves
five seconds for an interruption, a second start and braking. It waits for the
blocker to move while that reserve and the gap permit waiting. It requests
departure when the reserve runs low, the gap margin reaches two seconds or
stable observation time reaches the nominal trip duration. If even driving
at the speed cap cannot meet the deadline, it declines a new conditional pass.

A previously interrupted pass can resume at the next checked opportunity.
If the original lane is clear again, a stopped car in the refuge can return
directly to FOLLOW. The deadline never authorizes an unsafe route or removes
an existing yield.

On the staged route the planner checks each swept section separately.
It divides the distance to the start of the section by the ego speed cap
to bound the earliest arrival. The planner intersects the buffered
sweep with the strip traced by the opposing vehicle's full width. The
rear bumper must have cleared this intersection by the earliest arrival
even under continuous braking at 4 m/s² down to rest. Otherwise the
usual gap check still applies. This model assumes a fixed opposing heading and
bounded braking. A sharper brake or a turn can invalidate the estimate.

Losing a track normally resets the observation window. During a staged
departure, a receding vehicle can leave observation after its last measured
body has cleared the ego and the entire installed path. This check uses
both vehicles' bounding radii and the clearance margin. Losing a track
ahead or alongside still cancels the departure. A stop in the opposing
lane may leave no feasible recovery.

The opportunity suite uses an 80 s observation horizon. To measure deadline
sensitivity, change only `--mission-deadline`. A late contact-free arrival
has `safe_completion=true` and `on_time=false`. The recorded `elapsed` starts
at the checkpoint at 1 s. The deadline is checked at arrival before the five
seconds of additional contact monitoring. `launch_history` records changes in
scheduling advice. `gap_starts` counts actual starts.

```bash
python tools/check_behavior_counterfactuals.py --suite opportunities \
  --sustained-gap --compact-bypass --stage-approach --wide-clearance \
  --mission-deadline 80 --output logs/deadline
python tools/summarize_behavior_counterfactuals.py logs/deadline \
  --output logs/deadline-report
python tools/check_behavior_dynamics_carla.py --compare-deadline 80 \
  --wide-clearance --port 2100 --output logs/deadline-carla
```

Omit `--mission-deadline 80` in BasicSim to reproduce immediate entry on
the same route. Omit `--wide-clearance` for the initial 4.20 m offset.
The wider variant uses 4.35 m and extends the first lane change from 20
to 21 m. Both stay within the original road boundary. The CARLA comparison
changes several factors at once. Use `--staged-only` to rerun the scheduled
arm on an idle server. See the [results and limits](validation/behavior-deadline-20261213.md).
