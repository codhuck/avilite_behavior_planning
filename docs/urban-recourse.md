# Urban route recourse

This opt-in experiment connects a categorical diffusion selector to a native
AVLite task and the Town10 CARLA bridge. It does not change installed profiles.
The mission is to reach one destination through either of two directed routes.
Ego first stops before their junction, observes traffic, and chooses a route
continuation or a two-second wait. A stationary obstruction on the direct route
can cause a longer detour to the same destination. There is no teleportation or
lane jump. A moving background vehicle remains under CARLA Traffic Manager.

## Run

From this checkout, with AVLite and the CARLA Python API installed:

```bash
python tools/check_urban_recourse.py --backend basicsim \
  --cases clear blocked both_blocked dropout \
  --policies rule classifier diffusion adaptive_diffusion \
  --output ../logs/urban-recourse-new

python tools/check_urban_recourse.py --backend carla --record \
  --cases blocked --policies adaptive_diffusion \
  --output ../logs/urban-recourse-carla-new
```

CARLA must be an idle 0.9.16 server with Town10HD_Opt. Existing vehicles, walkers
and sensors cause refusal; the runner does not delete them. Only owned actors
are removed, and world settings are restored. `--port` selects a server.
Use a new output directory. `--prepare-only` writes routes and resolved fixtures.
`--speed` is the requested cruise speed in m/s, not achieved average speed.

The four cases keep the destination fixed: an unobstructed route, one blocked
branch, both branches blocked, and a perception dropout during approach. The
both-blocked case expects holding rather than mission completion; those outcomes
are reported separately. It is not included as a successful completed mission.
All physical acceleration, collision, road-boundary and regulatory checks remain
active. Baseline and learned policies use identical controllers and guards.

## Execution contract

`UrbanRecourseTask` runs after perception at the executor's `before_replan` hook.
The initial route ends before the junction. At rest it acquires a motion hold
and submits an immutable snapshot to one proposal thread. The simulator and
control loop continue while the proposal is computed. No actor or executor
handles enter the worker. NumPy inference checks a monotonic-clock deadline at
each reverse step. An executor watchdog can use a freshly checked rule proposal
if the worker is late. Cancellation is cooperative; a thread is not a hard
real-time or process-isolation guarantee.

Before handover, the task checks map identity, request generation, proposal age,
fresh observation time, current route blockage, remaining mission time and actual
standstill. It then calls `PlanningCoordinatorTask.request` with `road-rules` and
the chosen route. The normal coordinator validates and installs the complete
planning stack; only a confirmed installation releases the motion hold. Unknown
observations keep the stop. A changed map, disabled execution tasks or a reset
invalidates this mission. Reset requires a new mission task.

The short budget uses two reverse transitions/eight samples when the observed
cost margin exceeds 15 seconds; close alternatives use twelve transitions/32
samples. Both schedules end at zero noise using the existing collapsed D3PM
posterior. `--budget` caps inference wall time. The margin rule is an engineering
heuristic, not a learned optimal allocation of computation. `diffusion` always
uses twelve transitions/32 samples; `classifier` uses the matched direct model.
Inputs outside the declared training envelope use an explicit rule fallback.
A watchdog-expired worker result is discarded even if it finishes soon after
cancellation. It cannot overwrite a fallback choice.

```mermaid
flowchart LR
    P[Current observations] --> S[Detached mission snapshot]
    S --> D[Rule / classifier / diffusion]
    D --> V[Freshness and route checks]
    D -->|timeout or invalid proposal| F[Rule fallback]
    F --> V
    V -->|accepted at standstill| C[AVLite planning coordinator]
    C --> R[Road planning stack]
    V -->|rejected| H[Keep motion hold]
```

## Model and observations

`models/urban_recourse` contains a separate urban checkpoint. Its named feature
schema rejects the older parking model. Inputs are candidate length, nominal
travel time, current blockage/density/clearance, remaining mission time, wait
indicator, observation age, ego speed and turning cost. Candidate order is not
an input feature. Model votes choose the action among admissible candidates;
they are not silently replaced by the rule winner.

The training teacher minimizes an explicit observed routing cost, with a penalty
for waiting. Training uses synthetic contexts, not CARLA outcome labels or future
actor schedules. The matched classifier has the same features and hidden width.
Disjoint generated train/validation/test contexts test imitation of that cost;
they do not establish physical success, map generalization, or diffusion superiority.

```bash
# Requires optional CPU PyTorch for training; inference uses NumPy.
python tools/train_urban_recourse.py --epochs 100 \
  --output ../logs/urban-recourse-models-new
```

Pass that directory with `--models` when evaluating. Checkpoints are loaded from
NPZ with pickling disabled. Logs include model digest, reverse schedule, actual
votes, wall time, fallback reason, request snapshot and installed strategy.

Both backends currently expose simulator-state objects within 60 m. This is
neither camera/LiDAR perception nor an occlusion model. A route judged admissible
is not a promise that it will remain clear: the ordinary road behavior layer
still reacts to vehicles, crossings, signs and lights during execution. Travel
times are estimates, not calibrated completion probabilities. This experiment
repairs one suffix before one junction; it does not implement unrestricted
mid-route replanning, automatic lane-change geometry or arbitrary mission graphs.

`summary.json` separates `mission_completed`, `selected_route` and full `passed`
status. Each run captures the core/plugin Python sources, dependency versions,
resolved scenario, traces and a copy of the evaluated model. Pedal telemetry
separates requested commands from the control actually applied by CARLA. Vehicle
commands are acknowledged before the next physics tick. The Audi A2 adapter
coasts for gentle requests below 2 m/s to avoid tiny service-brake pulses; urgent
braking and standstill holding remain active. Requested acceleration is capped
at 1.5 m/s² in this fixture; measured acceleration is still evaluated against the
unchanged 3 m/s² limit.

Keep failures and source fingerprints when comparing policies. Exit 1
means a driving criterion failed; exit 2 means sources changed during the matrix.
