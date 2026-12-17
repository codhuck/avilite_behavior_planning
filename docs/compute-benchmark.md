# Paired computation and motion experiments

This protocol evaluates `ComputeParkingTask` through AVLite's synchronous executor.
The same parking solver, controller, collision checks, goal prefilter and retry
rules are used by all methods. The learned methods load frozen checkpoints.
No outcomes from these evaluation series are used to train or select those
checkpoints.

## Run

From the plugin checkout in the AVLite environment:

```bash
python tools/check_compute_benchmark.py --output logs/compute-comparison
```

The default is 150 BasicSim episodes: five layouts, five conditions and six
methods. Layout seed 0 is reserved for timing calibration. Seeds 101–105 create
different bay positions and approach lengths within the admitted geometry family.
They do not create five independent city maps. Each method receives the same
layout and obstacle schedule. Method order rotates between paired conditions.

The [5 December report](validation/compute-benchmark-20261205.md) records a
200-episode BasicSim series and a 60-episode CARLA series using frozen models,
including unsuccessful missions. It does not find a completion-success advantage
for diffusion over the matched classifier.

Inspect a protocol without starting simulation:

```bash
python tools/check_compute_benchmark.py --output logs/compute-plan --plan-only
```

Use a new output directory to execute it; existing directories are never overwritten.
To vary diffusion candidate count, add `diffusion_8` and `diffusion_48` to
`--methods`. The ordinary `diffusion` method uses 24 chains. These variants use
the same checkpoint and 50 ms inference cap; they do not retrain the network or
change its reverse-transition schedule.
The inference cap is checked between model operations. It is a fallback
threshold, not an operating-system guarantee that a call finishes within 50 ms.

For CARLA, use an otherwise unused server with the matching Python client:

```bash
python tools/check_compute_benchmark.py --simulator carla \
  --output logs/compute-carla --layouts 101 102 \
  --cases open changed_obstacle tight_deadline
```

The runner refuses a world containing vehicles, walkers or sensors, replaces the
map with a flat OpenDRIVE pad, enables synchronous 50 ms ticks and disables
rendering. It destroys owned actors and restores the pad's previous simulation
settings on exit. It does not restore the original map or stop the server.

## Conditions

| Condition | Difference from the clear case |
| --- | --- |
| `open` | Two empty bays, 120 s mission deadline |
| `occupied_near` | A car occupies the first bay from the first observation |
| `changed_obstacle` | A car is inserted into the first bay at simulation time 1 s; each search result has an extra 4 s delay |
| `delayed` | Clear scene; each search result has an extra 4 s delay |
| `tight_deadline` | Clear scene; deadline reduced to 85 s |

The delay is injected after genuine search. It is a controlled result-latency
stress test, not a measurement of a harder planning problem. Runtime calibration
does not receive the future delay. The scheduler sees only currently present
obstacles; the future event schedule is kept by the environment adapter.
CARLA inserts a physical parked vehicle. This is not a moving pedestrian test.
BasicSim observes conservative parked-car polygons; CARLA observes actual actor
footprints. Results from the two backends are kept separate.

## Comparators

| Method | Decision |
| --- | --- |
| `early` | Nearest reachable bay, full effort, fast approach |
| `stop` | Same selection, stop while computing |
| `slow` | Nearest reachable bay, full effort, runtime-aware approach |
| `compute_only` | Rank bay and effort without approach cost; fast approach |
| `joint` | Joint finite enumeration of bay, effort and approach speed |
| `classifier` | Direct learned selection using the matched classifier |
| `diffusion` | Categorical reverse-chain selection with 24 proposals |

Every method keeps the stopping-distance guard and may retry after failed search.
`joint` also adjusts approach speed using the remaining runtime estimate during
search; the neural methods execute their selected speed. These are whole-policy
comparisons, not an isolated architecture ablation between rules and networks.
Classifier and diffusion do share their execution path.
This cohort uses the refined categorical checkpoint and its matched classifier.
The completion-guided and adaptive-budget variants from earlier experiments
are not included in these method names.

## Evidence and interpretation

Before calibration, `protocol.json` records all layouts, execution order, deadlines,
checkpoint hashes and source hashes. `sources.zip` preserves the plugin's research
source files. The final summary checks that sources and checkpoints did not change.
Calibration runs separately; each episode receives a fresh copy of its timings.
Each full trace is saved immediately. Partial or interrupted series remain marked
`complete: false`. Infrastructure errors stop the run; ordinary task failures do not.

The primary metric is completion before the declared simulation deadline without
collision or boundary violation. A safe stop is a failed mission. Rule fallbacks
are retained and counted; they are not relabeled as neural executions. The report
also includes dispatch counts, rejected handovers, age of the scene snapshot at
handover, stopped time during computation, and selection latency p50/p95/maximum.

Paired comparisons match layout, condition and policy seed. Confidence intervals
for success differences resample layouts as clusters and are omitted for fewer
than five layouts. Wilson intervals on aggregate success are descriptive because
multiple conditions share a layout. Time differences include only pairs where
both methods succeeded; that conditional statistic must be shown alongside success
rates, never used to make failed methods appear faster.

Run timing comparisons without other simulation, training or test workloads.
The same policy seed does not fix operating-system scheduling or asynchronous
worker completion time. The simulation clock advances in 50 ms increments;
deadline detection and braking can end a failed episode just after its deadline.
The success check still uses the declared deadline without extending it.
Ticks are wall-paced while search is pending; other ticks run as fast as the
backend permits. Completion times and mission deadlines use simulation time.

These tests address computation overlap, scheduling and stale results. They do
not test generation of multi-skill sequences, reproduce MCTS/PPO results from
other papers, establish perception robustness or demonstrate real-road safety.
The vehicle starts stationary. Controllers stop at fixed initiation poses, so
this protocol does not establish preservation of a moving handover region.

## Relation to prior experiments

- [Concurrent Planning and Execution, IJCAI 2025](https://ijcai.org/proceedings/2025/0943.pdf): compare dispatch during computation with waiting for a complete result.
- [Effort Allocation for Deadline-Aware TAMP](https://arxiv.org/abs/2410.05828): compare alternatives under deadline and uncertain runtime; our enumeration is not their MCTS algorithm.
- [Staleness Deadlines](https://arxiv.org/abs/2611.26858): measure invalidated results and mission outcomes under latency; our scheduled insertion is a smaller controlled test.
- [Generative Skill Chaining](https://proceedings.mlr.press/v229/mishra23a.html): motivates a separate future sequence-composition experiment. The current model selects one next maneuver.
- [DiffusionDrive](https://arxiv.org/abs/2411.15139): motivates measuring candidate-count cost and quality together; our model is a categorical task selector, not its trajectory decoder.
