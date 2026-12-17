# Passing with an exit option

This experiment runs the behavior plugin in a dedicated simulator harness.
It leaves the default AVLite profile, ROS and vehicle interfaces unchanged.
BasicSim uses the plugin's PlanningBasicSim and DirectionalAckermannCommand.
CARLA uses Audi A2 physics and a dedicated control adapter on Town05 road 37.
By default, vehicles and walkers follow the same schedule for every policy.
The optional mixed traffic profiles let drivers react to ego motion.
The policy receives their exact current road-frame states. There is no camera
or LiDAR inference in this benchmark.

## Run locally

Use the plugin checkout inside an AVLite workspace. The test environment used
Python 3.10.22, NumPy 2.2.6 and matching CARLA 0.9.16 client and server.
Use a fresh output directory for each experiment. The fitted weights are also
in `models/recovery_choice/model.json`. Supply this path to `--model` to skip fitting.

```bash
export PYTHONPATH="$PWD/..:$PWD/tools"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
out=$(mktemp -d)
python tools/recovery_study.py fit "$out/fit" --count 5000
python tools/recovery_study.py basic "$out/basic" --count 100 --first 50000 \
    --model "$out/fit/model.json"
python tools/analyze_recovery.py "$out/basic"
```

For the physics comparison, start a dedicated CARLA instance with Town05
loaded and no traffic on localhost port 2490. The runner temporarily changes
the clock and rendering settings, spawns its own actors and restores settings
on normal exit. Never point it at a shared simulation.

```bash
python tools/recovery_study.py carla "$out/carla" --count 10 --first 90000 \
    --port 2490 --workers 3 --model "$out/fit/model.json"
python tools/analyze_recovery.py "$out/carla"
```

Use `--count 1 --families rear mixed pinch` for a smoke test.
Add `--resume` to the same drive command after interruption. Existing
trial JSON files are preserved. The runner checks the model, matrix and
research source hashes. It does not pin the entire Python environment.
The analysis requires complete matched sets. It selects the first available
reference in the order `interactive`, `opportunity`, `recovery`.

## Data flow

1. Sample ego and tracks every 50 ms. Reconsider the maneuver every eight
   ticks. The last two observations provide acceleration and lateral drift.
2. Prepare three candidates for following or returning, passing, and yielding.
   Selectors take one immutable scene per job. In the worker configuration,
   three processes compute paths, clearances and fallback scores. The simulator
   waits at the decision boundary. The serial path vectorizes the same work.
3. Compare four seconds of motion under nominal traffic, braking ahead and
   acceleration behind. After the first second, evaluate braking in the
   current corridor and braking toward the route lane. The reserve is the
   largest fraction of hypotheses covered by one fallback. It is a geometric
   proxy with no calibrated probability or guarantee of stopping.
4. Apply common feasibility rules, including a six-second rear approach check
   for a new pass. With traffic closing from behind in the next lane, require
   a previous observation of the same vehicle within 0.6 s and ego deceleration
   at most 0.5 m/s². This check applies on entry, while the ego is still near
   its lane centre. A pedestrian near the crossing can require braking. If
   every proposal fails, the controller requests braking and records the event.
5. Execute one command through the same steering state. The public submit and
   commit methods also support polling. An updated scene up to 150 ms old
   relative to the pending observation causes a fresh evaluation. Older or
   inconsistent input raises an error. The calling system owns fault handling.

## Interpretation

The five default modes are a reactive rule tree, a hand-scored rolling planner, its
learned extension, the learned extension with recovery scoring, and a version
without vehicle acceleration and lateral drift estimates. Pedestrian velocity
is retained in every mode. The learned model is a quadratic ridge regression
trained on four-second proposal outcomes. The study does not invoke diffusion.

Success requires 175 m of progress, route-lane error below 0.45 m and lateral
speed below 0.6 m/s within 20 s. Contacts and corridor departures terminate a
run. Contact includes a swept rectangle test and, in CARLA, reported collision
events. Timing includes the selector and IPC, excluding physics and perception.
The overlap counter records intersecting worker time intervals. It does not
measure acceleration relative to the serial implementation.

Each trial JSON contains the decision trace. Its three prediction rows follow
home, pass, yield order. Each row contains four-second displacement in metres,
fraction of traffic hypotheses with a conflict, and target speed in m/s.
The audit checks matching schedule digests and, for scripted runs, observed
traffic on all shared decision ticks. Paired intervals resample matched seeds
within each family.
See summary.csv, families.csv, paired.csv and audit.json in each run directory.

## When to pass

The extra modes answer two questions. Can the vehicle finish the pass and
return in time? How much progress would it give up by staying behind the lead
for one more decision?

| Mode | Decision rule |
|---|---|
| `replan` | Compare the three current proposals with fixed scores. |
| `recovery` | Include the fitted score and the availability of a fallback. |
| `mission_only` | Penalise a late pass if following still reaches the goal by the deadline. |
| `no_wait_cost` | Also check the time available before rear traffic catches up, consider gap closure and reconsider a pass in progress. |
| `opportunity` | Include the estimated progress lost by waiting. |

For an impending pass, the selector forecasts seven start times spaced by
0.4 s. It updates the predicted following speed at each decision, then
checks the waiting segment and four seconds of passing. The seven booleans
in `opportunity.starts` describe nominal opportunities. The separate return
check can still veto a start. Read `allowed` and `action` for the decision.
`first_loss_s` and `next_open_s` give the first closed and open samples,
respectively. Zero refers to the present. Null means no such sample in 2.4 s.

The cost compares starting now with the best progress after delays of 0.4,
0.8 and 1.2 s or remaining behind the leader. All proposals share the same
four-second endpoint. Dividing the distance lost by cruise speed gives
`wait_cost_s`, a proxy for delay. The return estimate includes 5.6 m of
longitudinal clearance, one observation interval and a three-second lateral
transition. The rear budget assumes constant relative speed. The selector
requires that budget to cover the estimated return up to 1.2 s before
reaching lane centre. These approximations are specific to this simulator.

Run the following from Bash with the environment and fresh output folder
above. The CARLA commands use the same dedicated instance described earlier.

```bash
methods=(--model models/recovery_choice/model.json --modes recovery replan mission_only no_wait_cost opportunity)
gaps=(--families window_short window_medium window_long)
python tools/recovery_study.py basic "$out/basic_v7" --count 100 --first 230000 "${methods[@]}"
python tools/recovery_study.py basic "$out/windows_basic_v7" --count 100 --first 240000 "${methods[@]}" "${gaps[@]}"
python tools/audit_pass_windows.py "$out/windows_basic_v7"
python tools/recovery_study.py carla "$out/windows_carla_v7" --workers 3 --count 10 --first 220000 "${methods[@]}" "${gaps[@]}"
python tools/recovery_study.py carla "$out/carla_v7" --workers 3 --count 10 --first 210000 "${methods[@]}"
python tools/analyze_recovery.py "$out"/{basic_v7,windows_basic_v7,carla_v7,windows_carla_v7}
```

In each triplet, the initial positions, ego speed and lead motion stay
fixed. Only the speed of the rear vehicle changes. At constant speeds it
would reach a 5.6 m longitudinal gap in 6.5, 8 or 11 s. These are closing
times. The available interval for starting a pass can be much shorter.
The paired analysis resamples each triplet together. The BasicSim replay
checks the six future start flags against fresh common admission checks
while following the leader. It cannot establish whether executing each
hypothetical pass would have succeeded.

## Mixed traffic

The leader brakes to 1 m/s while a faster vehicle closes from behind in the
passing lane and a pedestrian crosses both lanes. Choose the traffic model
independently of the ego policy.

| `--traffic` | Drivers |
|---|---|
| `script` | All road users follow the original schedule. |
| `responsive` | The driver in the passing lane reacts to closing speed, lateral motion and the crossing. |
| `following` | A second driver follows the ego car in its starting lane. Both rear drivers react. |

The two reactive profiles require `--families mixed`. The leader and walker
keep their original schedules. Rear drivers use a shared snapshot delayed
by 6–12 ticks (0.30–0.60 s), with the initial frame held during warm-up.
Acceleration is limited to −6 through +2 m/s². CARLA moves these actors
kinematically. Only the ego vehicle runs with vehicle physics.

The `interactive` policy builds on `opportunity`. It limits acceleration
behind the leader during a rolling pass and adjusts approach speed to the
estimated time the walker needs to clear the road. The crossing veto takes
priority. All policies use the same steering feedback, including the
low-speed correction for a restart after yielding.

Run each profile on identical seeds. The mixed family adds 700 to `--first`.
Repeat the commands in a fresh output directory when changing source code.

```bash
args=(--families mixed --model models/recovery_choice/model.json --modes opportunity replan interactive)
for traffic in script responsive following; do
    python tools/recovery_study.py basic "$out/basic8_$traffic" --traffic "$traffic" \
        --first 270000 --count 100 "${args[@]}"
    python tools/recovery_study.py carla "$out/town8_$traffic" --traffic "$traffic" \
        --first 280000 --count 30 --workers 3 "${args[@]}"
    python tools/analyze_recovery.py "$out/basic8_$traffic" "$out/town8_$traffic"
done
```

`traffic_sha` identifies the nominal schedule. A reactive run also records
`ego_inputs` every 50 ms and a digest of the resulting traffic in `realized_sha`.
The analysis replays those inputs and checks the tracks at each decision,
the digest and the driver statistics. `responding_runs` counts runs where a
rear driver braked in response to ego at least once. The audit field
`different_traffic_at_common_ticks` counts matched scenes where policies
induced different traffic at a shared decision time. A background collision
ends the run with `background_contact` and counts as a failure.

## Comparing roads

The named CARLA courses use the same 175 m task and 20 s deadline. They
sample distance along the centre of the selected driving lane at 0.5 m
intervals. OpenDRIVE station spacing can differ from lane distance on bends.
Omit `--course` to retain the original Town05 road 37 station convention.

| Course | Map | Road | Starting lane | Passing lane |
|---|---|---:|---:|---:|
| `town03-67` | Town03 | 67 | −2 | −1 |
| `town04-45` | Town04 | 45 | −4 | −3 |
| `town05-38` | Town05 | 38 | −3 | −2 |
| `town05-37` | Town05 | 37 | −2 | −1 |

Use a dedicated empty simulator. Load the matching map before running each
course. The study uses the `_Opt` maps with optional layers disabled.
The CLI checks both lanes for width, direction, junctions and broken
markings. It records the simulator version and hashes of the OpenDRIVE
map and lane reference in `protocol.json`. A mismatch prevents resuming.
Use a new directory when changing the map, evaluation code or model.

The simulator removes outgoing traffic actors 45 m beyond the finish.
The analytical tracks continue in the observations and replay. All runs
use the same idealised road-frame inputs. The pedestrian is a scripted
crossing event on a closed course. These tests do not validate intersection
navigation, pedestrian detection or the legality of a pass on a public road.

Run the following from the plugin directory using the environment above.
The function expects a loaded map and leaves map selection to the caller.

```bash
run_mixed_course() {
    local course="$1" traffic
    for traffic in following responsive script; do
        python tools/recovery_study.py carla "$out/${course}_$traffic" \
            --course "$course" --traffic "$traffic" --families mixed \
            --modes opportunity replan interactive --model models/recovery_choice/model.json \
            --first 280000 --count 30 --workers 3 --resume || return 1
    done
}

# With Town03 loaded
run_mixed_course town03-67
# After loading Town04
run_mixed_course town04-45
# After loading Town05
run_mixed_course town05-38
run_mixed_course town05-37
python tools/analyze_courses.py "$out"
```

The combined analysis rejects incomplete sets, mismatched schedules,
duplicate road geometry and changes to the evaluation settings. It writes
`courses.csv`, `summary.csv`, `all_runs.csv`, `audit.csv` and `paired.csv`.
In the last file, a win is a finish for `interactive` and a failure for the
baseline on the same road, traffic profile and seed. The confidence interval
and paired sign-flip test keep all repeats of a seed together. With the
settings above, 1,080 runs correspond to 30 sampled initial conditions.
Use the road-specific tables for differences between maps.

### Diffusion during a lane change

This experiment keeps the `interactive` selector and longitudinal control in all three arms.
The baseline tracks the lane target directly. The other arms ask a nuPlan Diffusion Planner
checkpoint to refine the lateral path when a pass or return starts and once more during
alignment. Each direction has at most two requests per run. A prediction can change later
behavior indirectly through the vehicle's motion.

| Mode | Observation used by the solver | Decoder calls per completed request |
| --- | --- | --- |
| `interactive` | No diffusion | 0 |
| `diffusion` | Initial scene throughout, 11 solver steps | 12 |
| `refresh` | Update after step 5, transport existing samples into the new ego frame, reset solver history, finish 10 steps | 12 |

The second observation arrives at 150 ms. The controller can use the result at 300 ms.
These are simulated delays. The CPU worker runs synchronously in two stages, each
with a measured 150 ms budget. Refresh adds an encoder pass. Compare the actual
elapsed times separately from decoder counts and selector latency.

Inputs use straightened lane coordinates, current ego motion and up to two seconds
of tracks. The model sees both lanes. The selected maneuver sets the reference for
projecting its 80 predicted points onto a smooth lateral correction. The correction
is limited to 35 cm over at most 20 m. The tracker samples it 0.45 seconds ahead.
A discontinuity, poor fit, failed clearance check or loss of a recovery option can
veto it. The controller rechecks the proposal every 50 ms and drops it when the
maneuver changes, a crossing or braking decision intervenes, or it expires.

Run from this checkout with the separate CPU environment, the local fork containing
`diffusion_planner/research/refresh_sampler.py` and the matching `checkpoints/args.json`
and `checkpoints/model.pth`. Use trusted weights. The plugin does not download them.

```bash
out=../artifacts/diffusion-study
dp="$PWD/../external/Diffusion-Planner"
worker="$PWD/../external/diffusion-planner-env/bin/python"
run_diffusion_course() {
    python tools/recovery_study.py carla "$out/${1}_following" \
        --course "$1" --traffic following --families mixed \
        --modes interactive diffusion refresh --first 280000 --count 30 \
        --workers 3 --model models/recovery_choice/model.json --resume \
        --diffusion-root "$dp" --diffusion-python "$worker"
}
# Load the corresponding map before each group.
run_diffusion_course town03-67
run_diffusion_course town04-45
run_diffusion_course town05-38
run_diffusion_course town05-37
python tools/analyze_courses.py "$out" --profiles following
python tools/analyze_refinements.py "$out"/*_following \
    --diffusion-root "$dp" --diffusion-python "$worker"
```

Here `paired.csv` compares `refresh` with each other arm. The last command replays
the saved observations and selected maneuvers through the model and tracker. It
checks predictions, release times, vetoes and steering changes before writing
`events.csv` and `replay.json` in each course directory. The controls in an event
are time, offset in metres, nominal steering and revised steering before the
CARLA adapter applies its road curvature correction. A released proposal can
leave steering unchanged when the rate limiter is active.

### Speed and lane guidance

The two additional modes use the same checkpoint, steering limits and behavior selector.
In `guided` the observation stays fixed. In `guided_refresh` the model receives a
fresh scene after step 5. The new reference is built in the updated ego frame.

The worker samples the selected lane change at the observed speed for three seconds
in 100 ms increments. At each solver step it mixes the estimated clean ego positions
with this reference. The first position gets the full reference weight. A cubic taper
reduces the weight to nearly zero at the last sample. Other actors and the remaining
five seconds of the prediction get no direct correction. The last decoder call goes
to a regular DPM step instead of a separate denoise-to-zero prediction. Each complete
request uses 12 decoder calls in all four diffusion modes. The two refresh modes
also encode the scene a second time.

The continuity test applies to all four modes. The first displacement may exceed
100 ms of travel at the observed speed by at most one metre. The limit then increases
by 5 cm per step through the first 30 positions. The checks on the corridor, curvature,
predicted conflicts and recovery options still apply. Passing the continuity test only
shows that the sampled positions satisfy this bound. It does not ensure that the
vehicle will finish or that the proposed motion is dynamically feasible.

For a matched experiment, use a new output directory and the CPU worker setup above.
The `responsive` case has a reacting car in the passing lane. The `following` case
adds a reacting car in the route lane. The launch order rotates by seed.

```bash
out=../artifacts/reactive-study
run_guidance_course() {
    local course="$1" traffic
    for traffic in following responsive; do
        python tools/recovery_study.py carla "$out/${course}_$traffic" \
            --course "$course" --traffic "$traffic" --families mixed \
            --modes interactive diffusion refresh guided guided_refresh \
            --first 316000 --count 30 --workers 3 --model models/recovery_choice/model.json \
            --diffusion-root "$dp" --diffusion-python "$worker" --resume || return 1
    done
}
# Load each map on the dedicated CARLA server before running its courses.
run_guidance_course town03-67
run_guidance_course town04-45
run_guidance_course town05-38
run_guidance_course town05-37
python tools/analyze_courses.py "$out" --profiles following responsive
python tools/analyze_refinements.py "$out"/town*_{following,responsive} \
    --diffusion-root "$dp" --diffusion-python "$worker"
python tools/analyze_guidance.py "$out"
```

The resulting 1,200 runs cover 30 initial conditions repeated on four roads under two
traffic profiles. The offset for the mixed family is 700. The primary comparisons in
`paired.csv` use `guided_refresh` as the reference. Check `guidance.csv` for counts of
applied steering corrections and `first_requests.csv` for proposals issued before
the methods can influence the scene. The latter compares the initial observations
through the second sampling time. Subsequent requests can have different inputs.

To repeat the separate behavior comparison with the same traffic seeds in BasicSim,
run the following from the plugin directory.

```bash
for traffic in responsive following; do
    python tools/recovery_study.py basic "$out/basicsim_$traffic" \
        --traffic "$traffic" --families mixed --first 316000 --count 30 \
        --modes tree replan learned recovery no_intent interactive \
        --model models/recovery_choice/model.json --resume
    python tools/analyze_recovery.py "$out/basicsim_$traffic"
done
```

### Longitudinal control and late arrivals in CARLA

Use `--speed-feedback` to run the simulated Audi A2 with a bounded correction
for speed tracking error. The default adapter preserves the original commands.
With feedback enabled, each trial starts with a fresh tracker. The trace stores
requested acceleration, road grade, throttle and brake every 50 ms. The controller
also changes the brake gain, so a paired run measures the two changes together.

First run the preceding five-mode baseline. Use the same source revision and
model files for both arms. Set `baseline` to that output directory. The example
below assumes a dedicated server on port 2490. Load the corresponding map before
each function call. Keep the baseline, feedback and observation folders separate.

```bash
baseline="$out"
feedback=../artifacts/feedback-study
run_feedback_course() {
    local course="$1" traffic mode dest
    for traffic in following responsive; do
        for mode in interactive guided_refresh; do
            dest="$feedback/${course}_$traffic"
            if [ "$mode" = interactive ]; then
                dest="$feedback/interactive/${course}_$traffic"
            fi
            python tools/recovery_study.py carla "$dest" --speed-feedback \
                --course "$course" --traffic "$traffic" --families mixed \
                --modes "$mode" --first 316000 --count 30 --workers 3 \
                --model models/recovery_choice/model.json --diffusion-root "$dp" \
                --diffusion-python "$worker" --resume || return 1
        done
    done
    python tools/observe_timeouts.py --course "$course" \
        --model models/recovery_choice/model.json --diffusion-root "$dp" \
        --diffusion-python "$worker" "$feedback/late" \
        "$feedback/${course}_following" "$feedback/${course}_responsive"
}
run_feedback_course town03-67
run_feedback_course town04-45
run_feedback_course town05-38
run_feedback_course town05-37
python tools/analyze_feedback.py "$baseline" "$feedback"
```

`comparison.csv` pairs each run with its original controller by road, traffic
profile, seed and mode. `feedback.csv` groups the eight conditions sharing a
seed when estimating confidence intervals. If a full guided batch was repeated
on mains power in `ac/<course>_<traffic>`, the analysis uses that directory.
Pass the same directory to the timeout observer.

The observer repeats timed-out `guided_refresh` trials for up to 25 s. It checks
the original ego states and control demands through the first 400 steps, the
behavior and traffic at decision times, and distance at 20 s. A finish after
20 s is recorded as `late` with zero success. The distance projection at the
crossing assumes 2.4 m/s² up to cruise speed with no further interruptions.
Use it to locate lost time, not as a physical reachability bound.

### Pedestrian clearance

The interactive approach planner estimates when a moving pedestrian will leave
both lanes. It rounds the estimate up to a behavior update (400 ms). The target
speed accounts for travel until the last occupied update, reaction time and
braking distance. In that last interval it uses the predicted speed at the next
update to reserve stopping distance if the person pauses. The crossing veto
still takes priority. Once the observed path is clear, the planner uses a
higher gain to recover cruise speed. The acceleration limit remains 2.4 m/s².

A stationary person near the curb can be about to enter. The selector distinguishes
this from a person it has just tracked leaving the crossing. To retain an exit,
the same track must stay outside the protected corridor by at least one metre.
A lost track, a gap over 600 ms or motion back towards the road cancels it.
These checks use idealized tracks in a two-lane simulation.

To compare against the archived speed-feedback experiment, set `before` to
its output root. Run both modes in each new directory. Load the matching map
on the dedicated CARLA server before each course, as in the previous experiment.

```bash
after=../artifacts/crossing-study
run_crossing_course() {
    local course="$1" traffic
    for traffic in following responsive; do
        python tools/recovery_study.py carla "$after/${course}_$traffic" \
            --course "$course" --traffic "$traffic" --families mixed --speed-feedback \
            --modes interactive guided_refresh --first 316000 --count 30 --workers 3 \
            --model models/recovery_choice/model.json --diffusion-root "$dp" \
            --diffusion-python "$worker" --resume || return 1
        python tools/analyze_recovery.py "$after/${course}_$traffic" || return 1
    done
}
run_crossing_course town03-67
run_crossing_course town04-45
run_crossing_course town05-37
run_crossing_course town05-38
python tools/analyze_crossings.py "$before" "$after"
```

The analysis reads the old split directories and the new combined runs.
It reports how often the crossing veto fires in the final two seconds of
occupancy and measures the interval between observed clearance and arrival
of the ego footprint at the crossing. Clearance uses the scripted pedestrian
position for scoring only. The time column is capped at 20 seconds.

Use the separate interruption study to check for a premature entry or a vehicle
that fails to resume. When the walker reaches 1.2 m laterally, it either pauses
for 1.5 s or turns back to its starting curb. The control condition keeps walking.
Both modes observe up to 30 s. Arrivals after the original 20 s deadline
count as late. The interactive selector runs every 400 ms. Between decisions,
the controller checks the pedestrian track every 50 ms. When a pedestrian
pauses, the controller can ease braking after reaching the approach speed.
It cannot request positive acceleration from this correction. A yield command
has priority. A new entry resets the 1.25 s clearance timer. A missing track
cannot start that timer. This is a simulated acceleration constraint with
limited braking authority. Check the measured minimum interval in the logs.

For the paired test, keep the model, seeds, traffic profile and course fixed.
Only `guided_refresh` invokes the diffusion model for lateral corrections.
Use a fresh output directory. Set `before` to the archived interruption study
with the `basic`, `turns-town03` and `turns-town05` directories.

```bash
run_interruptions() {
    local name="$1" mode
    shift
    for mode in interactive guided_refresh; do
        python tools/study_crossing_changes.py "$after/$name-$mode" \
            --model models/recovery_choice/model.json --mode "$mode" \
            --diffusion-root "$dp" --diffusion-python "$worker" "$@" || return 1
    done
}
run_interruptions basic
# Load the corresponding town before each CARLA call.
run_interruptions town03-67 --course town03-67 --count 15 --kinds pause reverse normal
run_interruptions town05-37 --course town05-37 --count 15 --kinds pause reverse normal
python tools/analyze_crossing_changes.py "$after" "$before"
```

For a separate check, use Town04 road 45 and Town05 road 38, with
`--first 527200 --count 15 --kinds pause reverse`. Run the same harness with
the previous selector and driver in interactive mode into `$after/$name-before`.
Keep the two new runs alongside it. Run `python tools/analyze_crossing_changes.py "$after"`
without an archive argument. The comparison checks initial states, map metadata,
pedestrian schedules and recorded finish times. Reactive traffic can subsequently
respond differently to the ego car. Pairs sharing a seed are correlated.

### Timing at a pedestrian crossing

The interactive approach planner estimates how long a moving pedestrian will
occupy the two lanes. Inside 36 m it reserves some distance for acceleration
at the end of the wait. The estimate uses the observed track velocity. A
stationary pedestrian still limits speed on both lanes. The guard checks
occupancy every 50 ms and starts a 1.25 s timer on observed clearance. After
passing the crossing, cruise feedback runs at the same rate while the next
50 m are clear and the crossing is still within 80 m behind. Yield has priority.

Use the interruption command above for both revisions and both modes. Put
the archived runs in `$base/final` and `$base/holdout`, and all four new
course pairs directly in `$new`. Each folder is named `COURSE-MODE`.

```bash
python tools/analyze_arrival_window.py "$new" --baseline "$base"
# For a separate pair of interactive runs stored under old/ and current/
python tools/analyze_arrival_window.py "$replication" --replication town04-45
# For a scripted recovery_study.py run with interactive and guided_refresh
python tools/analyze_arrival_window.py "$lateral"
```

In `arrivals.csv`, the sum of three columns gives the finish time.

- `cruise_estimate` counts time until the pedestrian exits, the required
  interval and travel from the entry line to the goal at the target speed.
- `extra_wait` measures the delay between the end of that interval and actual
  entry. It includes moving approaches.
- `after_entry` measures time gained or lost relative to cruising over the
  remaining distance. The target speed is a reference, not a physical limit.

The lateral comparison checks that both runs started from the same state and
used the same actor schedule. In `lateral.csv`, `overrun` measures the largest
sampled excursion beyond the passing lane centre, in metres. Samples are
400 ms apart. Use the separate contact and boundary results for violations.

A return can become infeasible if a pedestrian interrupts a pass and the
slower car catches up. The interactive selector defers the return while a
vehicle in the route lane is within 6 m longitudinally, the ego is within
0.8 m of the passing lane centre on the return side, and a pedestrian is
ahead within 55 m. This applies only to an ongoing pass or yield with an
admissible passing lane. The crossing veto can still command a stop.

Use the `timing_band` column to separate runs where the clearance interval
expired at or after the deadline from runs that would have missed it even
at the requested cruise speed. The remaining late arrivals need further
inspection of the approach and acceleration. A timeout has no measured
finish time. Keep it in the denominator for the deadline metric.

## Interrupted crossings with matched speed control

The follow-up uses 175 m in 20 s, with observation through 30 s. An arrival
at exactly 20 s counts. A late finish and a timeout are separate outcomes.
The crossing guard requires 1.25 s after the pedestrian clears both lanes.
The scene generator sees the walker's schedule. The planner sees current
tracks and history only.

Use a dedicated empty server on the corresponding town. Run each command
from the plugin root with the environment above. The first four courses
reuse the previous crossing study to diagnose timing. For example, on Town03
run the following command, then repeat on Town05 roads 37 and 38 and Town04
road 45 using the course names in `DEVELOPMENT`.

```bash
study=$(mktemp -d)
python tools/study_consequences.py "$study" --course town03-67 --port 2490
```

The comparison uses Town04_Opt roads 22 and 23 (CARLA 0.9.16) and Town06
road 40 (0.9.15). Match the Python client to the server. Set `dp` to the
Diffusion Planner checkout with the refresh sampler and weights described
above, `npy` to its Python interpreter, and `previous` to the earlier
crossing study containing `arrivals.csv` and the per-course interactive
traces. Run once on each road, loading the appropriate town first.

```bash
python tools/study_consequences.py "$study" --course town04-22 --port 2490 \
    --diffusion-root "$dp" --diffusion-python "$npy"
python tools/analyze_consequences.py "$study" "$previous"
```

Each new road has 36 seeds. Each seed runs five times, rotating the order
of the policies. The two traffic profiles use reactive drivers, with an
extra following vehicle in one profile. The walker continues, pauses near
the far edge, reverses, pauses at the median, hesitates near the first
lane centre or pauses and turns back. There are three seeds per cell per
road. Traffic can diverge after the ego acts.

| Mode | What changes |
| --- | --- |
| `tree` | Rule priorities select the maneuver. |
| `replan` | Score fresh candidates at each decision. |
| `paced` | Use the interactive selector with the common approach speed cap. |
| `outlook` | Project a braking continuation after the first decision and check return clearance and finish times. |
| `guided` | Add lateral diffusion corrections to the selected corridor. |

All five share the approach cap and crossing guard. The projection is opt-in.
The diffusion worker gets a refreshed observation at 150 ms and can influence
steering from 300 ms in simulation time. The two calls are synchronous.
The audit replays reactive drivers at 20 Hz, checks launch states and
compares the resulting traffic hashes. It writes `development.csv`,
`development.json`, `validation.csv`, `groups.csv` and `paired.csv`.
The latter uses paired bootstrap intervals stratified by road and an exact
two-sided sign test for discordant pairs. The development cases reuse seeds
and have no inferential comparison.

A restart skips existing files only under the same protocol. After an
interrupted simulator session, reset the world before resuming. For a full
course repeat, use a separate output directory. Supply it to the analyzer
with `--repeat DIR`. This substitutes the entire repeated course, never
individual runs. Retain the interrupted series and report its results too.

### Restart checks and paired deadline runs

A new client on a paused CARLA server can see an empty frame zero even
when previous actors remain. On a dedicated server the course requests a
fresh snapshot before admission. It also compares the participant IDs
after spawning, checks destruction responses and verifies the empty scene
after each trial. If this fails, stop the experiment and reload the dedicated
world. The runner never removes actors owned by another session. The new
trial files include the starting frame, ego ID, sensor ID, per-track CARLA
IDs and a collision event list.

To check the effect of pedestrian reversal, start an empty Town04_Opt
instance with CARLA 0.9.16. From the plugin root run

```bash
study=$(mktemp -d)
python tools/study_crossing_deadlines.py "$study" --port 2494
python tools/study_crossing_deadlines.py "$study" --audit-only
```

This uses 24 new seeds across roads 22 and 23. Each seed runs both
crossing directions at four deadlines (20, 22, 25 and 28 s). Trials are
observed through 30 s. The selector receives the deadline at initialization.
The baseline for each pair is its own 20 s run. In `summary.csv`, `changed`
counts changes in the sequence of action and reason pairs. `motion_changed`
counts differences in the recorded ego states. Both counts include changes
in sequence length. Keep the four repetitions together when analyzing a
seed. A deadline sweep alone cannot establish an improvement in driving.

To check a historical experiment after source changes, pass
`--sources PATH` to `analyze_consequences.py` with the stored source tree
whose hashes are listed in the recording. This checks provenance only.
Traffic replay still uses the installed driver model. Use the original
checkout if that model changed.

### Control updates at a crossing

The Forecast comparison has an opt-in longitudinal update between behavior
decisions. Use `adaptive_entry=True` in `recovery_study.drive` with the matched
interactive policy and anticipation enabled. The default reproduces the
previous study. Both variants still apply the same crossing guard every
50 ms. The controller can release a crossing yield after a tracked exit on
a clear approach. During a return from the passing lane it can end a weak
braking command once the target speed is reached and the walker has passed
the car's lateral position. This adjustment uses the simulated Audi A2's
level-road resistance. It leaves the steering target unchanged.

On a dedicated empty Town04_Opt server running CARLA 0.9.16, run

```bash
python tools/study_crossing_control.py logs/control town04-22 town04-23 town04-45 --port 2494
python tools/study_crossing_control.py logs/control town04-22 town04-23 town04-45 --audit-only
```

Use the corresponding empty map for each subsequent invocation. The other
courses are `town03-67`, `town05-37`, `town05-38` and `town06-40`. Town06 uses
the 0.9.15 server and matching Python client. The runner leaves map loading
to the operator. Start with a fresh directory for each implementation.
An interrupted run resumes from the first missing file with the same protocol.
A stale actor inventory requires a clean dedicated world before retrying.

Each road's `pairs.csv` records the arrival time, entry margin, clearance
and outcome of both variants. A positive `saved_s` means the updated car
arrived sooner. Check arrival and contact flags before comparing times.
The 20 s deadline, 30 s observation limit and 1.25 s minimum entry interval
are fixed. Keep the 240 development pairs, 108 repeats, 48 pilot pairs and
48 fresh pairs separate. Only the last group was reserved for evaluation
after the control update was fixed. The pilot includes seeds 851000–851023
and 852000–852023. The fresh group starts at 861000 and 862000.

### Can the car finish a pass before a crossing?

The two-lane experiment accepts an optional `pass_check` argument to
`recovery_study.drive`. It requires the interactive selector with a mission,
`matched=True` and `anticipate=True`. The default is `off`. Three settings
use the same control updates and local checks.

* `observe` logs the prediction for a proposed departure and leaves the command unchanged.
* `defer` holds a new pass if no return fits the available road, traffic or stopping room.
  A missed time limit alone does not keep the car waiting.
* `staged` also considers a stop in the adjacent same-direction lane before
  returning. This fallback requires a projected speed at or below 0.15 m/s
  and a further 0.4 s free of predicted traffic conflicts. It is only a
  contingency check. The controller still responds to fresh observations.

The check only runs before departure, within 0.45 m of the route lane
centre. It cannot initiate a pass or cancel a lane change in progress.
The forecast integrates the first command for 0.4 s and samples 14 s at
0.2 s intervals. Both lane changes take 3 s in this model. The selector
uses recent observed tracks. It has no access to the pedestrian schedule.
A positive prediction is conditional on the projected speeds and gaps.
The model assumes two same-direction lanes, a single crossing and straight
road coordinates. It has no map-based checks for passing restrictions.

Run the following from the plugin checkout with the environment above.
The last two commands use an empty, dedicated Town04_Opt server for the
drives and local files for the audit.

```bash
python tools/study_pass_feasibility.py logs/pass-basic basic
python tools/analyze_pass_feasibility.py logs/pass-basic basic
python tools/study_pass_feasibility.py logs/pass town04-22 town04-23 --port 2494
python tools/analyze_pass_feasibility.py logs/pass town04-22 town04-23
```

Inspect `forecast.csv` for the first proposal of each observation run.
A positive observed outcome requires reaching the passing lane, returning
at least 5.6 m ahead of the lead with lateral speed below 0.6 m/s and
centre error below 0.45 m, before pedestrian clearance and within the
route and time limits. The remaining distance must cover 7 m, 0.5 s of
reaction and braking at 4 m/s². A later return can still complete the
mission. Check `pairs.csv` for the corresponding arrival times and
`summary.csv` for holds, timeouts and contacts. Near and standard layouts
share seeds. Report them separately. No default vehicle policy was changed.

### Estimating when the car will actually return

The lane sweep gives the earliest nominal return under the motion model.
The controller can start steering home later and take longer to settle near
the lane centre. The optional `ReturnEstimator` estimates this time difference
from a pass proposal. It uses speeds, gaps, the initial acceleration and the
nominal return trajectory. Its weights were fitted to the simulated Audi A2
with matched interactive control and adaptive crossing updates.

Pass the estimator to `recovery_study.drive` or `RecoverySelector` with
`pass_check="observe"`, a matched interactive mission and anticipation enabled.
For example, in the local study harness, after `load_plugin()`:

```python
from avlite_coordination_demo.planning.return_timing import ReturnEstimator
from avlite_coordination_demo.scenarios.recovery_study import drive

clock = ReturnEstimator.load("models/recovery_choice/return_timing.json")
trace = []
result = drive(
    traffic,
    "interactive",
    weights,
    world,
    trace=trace,
    observe_until=30,
    matched=True,
    anticipate=True,
    adaptive_entry=True,
    pass_check="observe",
    return_estimator=clock,
)
```

A feasible departure at a tracked crossing gets a `return_timing` record.
`eta_s`, `lower_s` and `upper_s` are durations measured from the decision.
Add the trace field `t` for simulation timestamps. The signed
`deadline_margin_s` measures time left at the estimated return. Arrival
at the end of the route is a different event. The interval is an empirical
error band for this experiment. It provides no clearance guarantee.

The original `pass_forecast.return_s` stays paired with the geometry and
braking distance of the nominal rollout. The calibrated clock has no
authority over steering, speed, pass admission or the crossing guard.
It stays disabled unless explicitly supplied.

Run on a dedicated empty Town04_Opt server. Omit `--run` to audit saved
traces offline. The optional `--archive` argument points at the earlier
directory containing `final` and `fixed` observation logs.

```bash
python tools/study_return_timing.py logs/timing --run --port 2494
python tools/study_return_timing.py logs/timing
```

The runner compares three estimates at the first departure in each trial.
They use the same recorded motion. Only proposals with a feasible nominal
return and a measured physical return contribute to timing errors.
`runs.csv` includes the excluded cases and `summary.csv` gives denominators,
median and mean absolute errors, the 90th percentile and the count of
estimates more than two seconds early.

To reproduce the bundled weights, supply the 444 updated-controller logs
from the crossing control study, with all seven course directories.

```bash
python tools/fit_return_timing.py logs/control logs/reproduced-timing.json
```

The fit uses Huber loss and gives repeated seeds equal total weight.
Seeds divisible by five are reserved for interval calibration. The
constant baseline is the median residual on the fitting split. Neither
the map identifier nor the scripted future of the pedestrian is a model
input. The future is used only to score the observed return.
