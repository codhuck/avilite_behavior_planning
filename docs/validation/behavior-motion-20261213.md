# Choosing a maneuver while moving

13 December 2026, research branch `research/diffusion-planning`. These
experiments use the synchronous AVLite task runner. They leave installed
profiles and the default planner unchanged.

## Decision and execution

At 1.5 s a moving vehicle encounters a stopped bus or an approaching walker.
The selector makes one request. The behavior tree checks observations, priority,
active commitments and skill availability on subsequent decisions. The task
brakes and acknowledges cancellation before switching. The request cannot
authorize a maneuver by itself. The three tasks use separate sets of weights.

The paired model fits a regularized logistic regression to the preferred
continuation of each saved state. The direct comparison fits two ridge
regressions to the same outcomes. The scene model excludes handover status.
The hybrid uses readiness when the paired score lies near zero. We selected
the regularization and that interval using validation utility. A contact or
boundary violation costs one point, a missed deadline earns zero and timely
completion earns one plus up to 0.25 for unused time. The paired fit excludes
utility differences of 0.001 or less. All continuations count in evaluation.

## BasicSim

Each split uses different traffic seeds and OpenDRIVE segments. Town01,
Town03 and Town04 supply training data, Town05 validation, Town02 and
Town07 testing. The 80 m segments are nearly straight. A synthetic passing
lane, constant target of 3 m/s and scripted participants limit generalization.

| Task | Train | Validation | Test | Runs including repeats |
| --- | ---: | ---: | ---: | ---: |
| Bus with oncoming traffic, optionally a walker | 48 | 16 | 48 | 248 |
| Walker entering view at 1.45 s | 24 | 8 | 16 | 192 |

For the bus, each of 28 scripts has planner preparation times of 0 or 10 s
and cancellation acknowledgement times of 0 or 1.6 s. These are injected
service times. Deadlines are 44 or 46 s from episode start. Two requests
share a process snapshot, observed features and RNG state. Three scripts
were repeated in all four conditions. All 24 repeated continuations matched.
The test set includes four scripts with late oncoming acceleration.

| Bus policy | On time / 48 | Timeouts |
| --- | ---: | ---: |
| Always wait | 16 | 32 |
| Always prepare | 22 | 24 |
| Ready only | 22 | 26 |
| Scene | 22 | 24 |
| Direct | 22 | 25 |
| Paired | 22 | 24 |
| Hybrid | 22 | 24 |

The hybrid requested preparation in all 48 tests. It actually passed the bus
18 times and yielded in 24 runs. No preparation-time pair reversed the
preferred request. Two acknowledgement pairs did, both at zero preparation
time (73142 and 73152). The hybrid missed both reversals. Four live tree
replays matched the selected outcomes and elapsed times. No contacts or
boundary violations occurred in the 224 distinct bus continuations.

At the crossing the alternatives were voluntary early yielding and the
ordinary reactive policy. Both retain mandatory yielding and collision
checks. Each continuation was repeated. All 96 repeats matched. On 16 test
decisions the paired policy chose reactive every time and finished on time
16 times, matching the reactive rule. It entered YIELD 12 times. Always
yielding early finished on time 12 times. On the slowest walker profile it
stopped even when the car could clear the crossing before the pedestrian
arrived. The initial fixture exposed the walker from the start and the
planner held the car stationary. The revised fixture tests late visibility.

On the [earlier parking data](behavior-transfer-20261213.md), the hybrid got
both actions right in three of five known readiness reversals. It completed
32/64 on time without contact. The readiness rule achieved 35/64 with one
contact. With the same rear traffic check for both, each reached 31/64
without contact. These cases informed development.

## CARLA

CARLA 0.9.16 simulated the ego Audi A2 on a flat OpenDRIVE surface. Town
labels refer to transferred lane geometry. Other participants were scripted
and observations came from state tracks. Camera and LiDAR were not used.
The server was reset between trials. Six groups included 33 runs with
overlapping cases. No contacts or boundary violations were recorded.

| Group | Runs | On time | Timeouts |
| --- | ---: | ---: | ---: |
| Bay and exit, learned request with rear traffic guard | 8 | 2 | 1 |
| Clean and delayed exit pairs | 4 | 0 | 3 |
| Adaptive replanning replays | 5 | 1 | 2 |
| Bay and exit path comparison | 8 | 2 | 0 |
| Bus path comparison | 6 | 3 | 0 |
| Walker, learned request | 2 | 2 | 0 |

With 200 ms of injected track delay the last decision could exceed the
300 ms freshness bound between 200 ms planning ticks. The optional
`--adaptive` mode uses a 50 ms interval while the latest observation age
exceeds one simulator tick. It keeps the original expiry guard. On the
same five cases the fixed schedule timed out four times and never met
the deadline. A delayed bay approach now took 25.8 s after the decision
with 26 s available. A delayed Town10HD exit finished in 30.2 s. The two
Town06 exits still ran out of time. These are diagnostic reruns at higher
planning frequency, so they cannot establish a compute-matched gain.

The optional Diffusion Planner branch samples once at standstill after the
tree admits a forward route. It projects the predicted lateral offset onto
a smooth curve, caps it at 0.35 m and checks progressively smaller corrections.
The previous route remains available. For each of four cases we ran a
reference and immediate and 800 ms releases. Two parking cases also had
200 ms releases. Of ten samples, four entered the active route, four expired
and two were too short. Each sample took 11 model evaluations. CPU inference
blocks simulator stepping. The injected release times do not measure real
latency. This test does not update a running denoising process.

| Time after decision in seconds | Reference | Immediate | 200 ms | 800 ms |
| --- | ---: | ---: | ---: | ---: |
| Approach 5002 | 20.15 | 34.70 | 34.95 | 20.95 |
| Exit 6103 | 27.45 | 27.25 | 27.65 | 28.05 |
| Bus 73140 | 36.80 | 41.55 | — | 37.30 |
| Bus and walker 73141 | 44.90 | 44.90 | — | 45.65 |

The learned request and local diffusion correction showed no consistent
advantage. Further comparisons need new traffic families, additional
pedestrian timings, sensor tracks and matched compute budgets.

## Reproduction

Run from the plugin checkout with AVLite, the CARLA Python API, Linux fork
support, a directory of Town01–05 and Town07 XODR files in MAPS, and a new
output directory in OUT. OLD points to the previous parking experiment.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python tools/collect_motion_choices.py --maps "$MAPS" --output "$OUT/matrix" --workers 4
python tools/train_motion_choices.py --domain motion --matrix "$OUT/matrix" --output "$OUT/motion"
python tools/train_motion_choices.py --domain bay_exit --matrix "$OLD/matrix" \
  --guarded "$OLD/guarded/summary.json" --output "$OUT/bay"
python tools/check_motion_yield.py --matrix "$OUT/matrix" --output "$OUT/crossing"
python tools/check_motion_tree.py --matrix "$OUT/matrix" --fit "$OUT/motion" \
  --output "$OUT/live" --cases Town02-73142-p0-a0 Town02-73142-p0-a16 Town07-73152-p0-a0 Town07-73152-p0-a16
```

Use an idle, dedicated server on port 2100. The fixture replaces its world.
DP_PYTHON must provide the local Diffusion Planner research sampler
(`diffusion_planner.research.refresh_sampler.SamplingSession`) and nuPlan.
CHECKPOINT holds model.pth and args.json. Run one CARLA client at a time.

```bash
python tools/check_motion_tree.py --matrix "$OUT/matrix" --fit "$OUT/crossing" \
  --model paired --carla-port 2100 --output "$OUT/carla-crossing" \
  --cases Town02-yield-81140-0 Town07-yield-81153-1.6
python tools/check_motion_tree.py --matrix "$OLD/matrix" --fit "$OUT/bay" \
  --carla-port 2100 --adaptive --output "$OUT/adaptive" --cases \
  Town06-exit-5101-clean-0 Town06-exit-5101-delay-0 Town10HD-exit-6101-clean-0 \
  Town10HD-exit-6101-delay-0 Town10HD-bay-6001-delay-1
python tools/check_motion_diffusion.py --matrix "$OUT/matrix" --fit "$OUT/motion" \
  --python "$DP_PYTHON" --checkpoint "$CHECKPOINT" --carla-port 2100 \
  --output "$OUT/dp-motion" --cases Town02-73140-p0-a0 Town02-73141-p0-a16 --delays 0 0.8
python tools/check_motion_diffusion.py --matrix "$OLD/matrix" --fit "$OUT/bay" \
  --python "$DP_PYTHON" --checkpoint "$CHECKPOINT" --carla-port 2100 \
  --output "$OUT/dp-bay" --cases Town06-bay-5002-clean-0 Town10HD-exit-6103-clean-0 --delays 0 0.2 0.8
```
