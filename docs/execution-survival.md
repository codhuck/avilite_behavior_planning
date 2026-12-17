# Remaining execution time

The parking controller can take much longer than its geometric estimate. A
selector that ignores this may choose a feasible path which cannot finish before
the mission deadline. This experiment learns remaining-time distributions from
executed CARLA maneuvers and updates a forecast while the vehicle moves.

The duration model is a lognormal accelerated-failure-time model. It is separate
from the existing categorical diffusion network. The network is frozen; its
reverse transitions receive a duration-based preference over the same parking
actions. This does not generate a sequence of different mission tasks.

## Labels and training

A completed maneuver gives its remaining duration at each observed prefix. A
maneuver interrupted by its mission deadline gives a lower bound: completion
would have required more time. Its likelihood contribution is the survival
probability beyond that bound, not a successful completion at the timeout.
Collision and other competing failures are excluded from duration fitting and
remain failures in the mission statistics.

Prefixes are sampled every five simulation seconds after handover. Inputs contain
entry/goal geometry, search effort, elapsed time, current pose, speed, heading
error and distance traveled over the preceding three seconds. No future frames,
scenario identifiers, obstacle schedules or final outcomes enter these features.
Landmarks stop at least 0.5 seconds before the recorded endpoint; terminal
samples where completion is already known are not prediction examples.
Each trajectory has total fitting weight one.

The development cohort is the previous 60 CARLA episodes. Layouts 101–103 train
coefficients, layout 104 selects ridge strength, and layout 105 supplies a
retrospective diagnostic. These episodes had already been inspected; none is
presented as a new prospective test. The age-only ablation uses geometry, effort
and elapsed time but omits observed motion.

```bash
python tools/train_execution_survival.py \
  --input logs/compute-benchmark-carla-v2-20261205 \
  --output models/execution_survival_retrained
```

This writes to a new directory. The shipped experiment uses the frozen
`models/execution_survival/` artifacts, not this newly trained copy. Raw logs are
local research outputs and are not part of a normal plugin installation.

## Selection and monitoring

`SurvivalGuidedScheduler` estimates the time available after approach, search and
an optional caller-supplied `reserve_seconds` for later work. A preference
`strength * log(P(finish within available time))` guides the categorical model.
The classifier gets the same preference. The rule baseline directly enumerates
the admitted candidates and picks the largest forecast probability, breaking
ties by estimated time. All three retain the same nominal feasibility mask,
controller and handover checks. Guidance is a preference, not a safety certificate.

A decision is rejected when no continuation budget remains. Inference time is
charged using the simulation/wall-clock ratio. Unsupported observations and
inference-budget errors retain the base scheduler's explicitly logged rule
fallback. A fallback is counted and is not reported as a neural decision.

During the maneuver, `ComputeParkingTask` emits a `completion_forecast` every five
seconds. It includes a second, experimental forecast from `ExecutionClock`.
This clock compares the decline in predicted time-to-go with actual elapsed time.
A median pairwise slope over a 20-second window estimates the execution rate;
a 10-second warmup and rate bounds [0.2, 2.0] are fixed before evaluation. Remaining
durations are divided by that rate. This is a causal heuristic, not a trained
model or a guarantee of calibrated uncertainty. It can also worsen predictions.

Both forecasts observe the existing controller. They do not interrupt a maneuver,
switch planners, change braking, or automatically repair the remaining mission.
The optional reserve is supplied by the caller; no learned multi-task reserve is
claimed. The current CARLA comparison uses reserve zero.

## Fresh comparison

Use an otherwise unused CARLA 0.9.16 server and the matching Python client:

```bash
python tools/check_compute_benchmark.py --survival-study --simulator carla \
  --output logs/execution-survival-fresh
python tools/analyze_execution_survival.py \
  --input logs/execution-survival-fresh \
  --output docs/validation/execution-survival-local
```

The runner creates a flat OpenDRIVE pad and removes its own actors on exit.
It does not restore the original map or stop the server. See the
[benchmark guide](compute-benchmark.md) for server ownership and timing rules.

The default protocol has 75 episodes: five new layouts (301–305), three conditions
and five methods. Conditions are clear parking with a 120-second deadline, an
85-second deadline, and a hidden throttle multiplier of 0.55 starting at simulation
time 30 seconds. The last condition changes physical actuation, not the policy's
input or requested velocity. Braking remains unchanged. It is not sensor noise.

Methods are frozen diffusion and classifier, the same two models with survival
guidance, and exact risk enumeration. Every method has the same observer and
controller. The execution order rotates. Protocol, sources, checkpoints and
all outcomes are saved; incomplete cohorts are not analyzed as final results.
Layout 300 was used for engineering checks before this fresh cohort. Its
slowdown failures exposed overconfident timing predictions and motivated the
execution-clock heuristic. The disturbance family was therefore known during
development; only the evaluation geometries are fresh. No result from layouts
301–305 was used to fit or tune either forecast.

## Reading the scores

- Mission success requires completion within the deadline, without a collision
  or boundary violation. A safe deadline stop is a failure.
- Censored negative log likelihood includes successful and timed-out maneuvers.
  Lower is better. It remains conditional on reaching an eligible handover.
- MAE and 90th-percentile coverage use completed episodes only. They cannot
  describe the whole population of missions.
- Horizon Brier scores use only labels identifiable before censoring. Unknown
  labels are counted separately. This is not an IPCW-adjusted population score.
- Forecast methods are compared on identical recorded prefixes, regardless of
  which selector drove the vehicle. Cluster intervals resample layouts, not
  correlated frames. Five layouts still give weak evidence about generalization.

The domain is one vehicle, one parking maneuver family and simulator geometry.
There is no claim of real sensor validation, a traffic benchmark reproduction,
or a new diffusion architecture. The [research proposal](research/mission-recoverability.md)
separates these engineering results from a possible paper contribution.

## Recorded outcome

The [75-episode report](validation/execution-survival-20261205.md) finds lower
completed-only duration error with observed progress, but overconfidence under
the actuation change. The execution-clock ablation worsens pooled likelihood;
it remains diagnostic and is not recommended for control. Mission-success
intervals do not establish diffusion superiority.
