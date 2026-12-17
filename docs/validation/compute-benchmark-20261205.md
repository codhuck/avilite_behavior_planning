# Paired task-selection experiments — 5 December 2026

These are closed-loop AVLite parking runs with asynchronous search. The learned
policy chooses a bay, search effort, approach speed and whether to move while
computing. It does not generate a multi-task mission or a driving trajectory.
The checkpoints were frozen before evaluation. Failed missions are retained.

## Protocol

- Five generated geometries, seeds 101–105; one policy sampling seed, 41.
- BasicSim: eight methods × five conditions × five layouts = 200 episodes.
- CARLA 0.9.16: four methods × three conditions × five layouts = 60 episodes.
- Geometry, deadlines and obstacle schedules are paired within each backend.
- Method order rotates; each episode starts with a fresh copy of runtime calibration.
- Calibration uses a separate layout, seed 0, with three searches per effort.
- 50 ms simulation ticks; 120 s mission deadline, or 85 s in `tight_deadline`.
- A 50 ms inference fallback threshold; diffusion uses 8, 24 or 48 proposals.
- Identical path solver, controller, occupied-goal veto and handover validation.
- Only one timed workload runs at a time; the CARLA server stops before BasicSim.

`changed_obstacle` inserts a parked car at simulation time 1 s and delays each
search result by 4 s. `delayed` applies the delay without changing the scene.
Future insertions are not supplied to the selector. Both backends observe
simulator geometry; neither result measures sensor detection.

## Results

### BASICSIM

| Method | Completed in time | Collision episodes | Selection p50 / p95 (ms) | Rejected handovers |
| --- | ---: | ---: | ---: | ---: |
| `stop` | 25/25 | 0 | 0.03 / 0.03 | 5 |
| `compute_only` | 25/25 | 0 | 0.03 / 0.04 | 3 |
| `joint` | 25/25 | 0 | 0.05 / 0.06 | 5 |
| `diffusion` | 25/25 | 0 | 2.66 / 2.99 | 5 |
| `classifier` | 25/25 | 0 | 0.34 / 0.39 | 5 |
| `diffusion_8` | 25/25 | 0 | 1.78 / 1.89 | 5 |
| `diffusion_48` | 25/25 | 0 | 3.87 / 4.08 | 5 |
| `early` | 25/25 | 0 | 0.03 / 0.03 | 5 |

| Method | `open` | `occupied_near` | `changed_obstacle` | `delayed` | `tight_deadline` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `stop` | 5/5 | 5/5 | 5/5 | 5/5 | 5/5 |
| `compute_only` | 5/5 | 5/5 | 5/5 | 5/5 | 5/5 |
| `joint` | 5/5 | 5/5 | 5/5 | 5/5 | 5/5 |
| `diffusion` | 5/5 | 5/5 | 5/5 | 5/5 | 5/5 |
| `classifier` | 5/5 | 5/5 | 5/5 | 5/5 | 5/5 |
| `diffusion_8` | 5/5 | 5/5 | 5/5 | 5/5 | 5/5 |
| `diffusion_48` | 5/5 | 5/5 | 5/5 | 5/5 | 5/5 |
| `early` | 5/5 | 5/5 | 5/5 | 5/5 | 5/5 |

Recorded rule-fallback selections: 0. Neural episodes with verified named-model dispatches: 100/100. Boundary-violation episodes: 0.

The 24-proposal diffusion success difference against the classifier is +0.0 percentage points; the exploratory layout-bootstrap 95% interval is [+0.0, +0.0]. There are 25 paired episodes but only 5 layout clusters.

Among the 25 pairs in which both methods succeed, diffusion minus classifier mean completion time is -1.03 simulation seconds. This conditional timing excludes failures and is not an overall ranking.

For successful clear-scene episodes with one dispatch, median actual minus predicted completion time is -25.28 simulation seconds (n=40). The prediction combines measured search runtime with an analytic maneuver-duration estimate; it is not a calibrated completion probability.

### CARLA

| Method | Completed in time | Collision episodes | Selection p50 / p95 (ms) | Rejected handovers |
| --- | ---: | ---: | ---: | ---: |
| `joint` | 12/15 | 0 | 0.05 / 0.06 | 5 |
| `diffusion` | 12/15 | 0 | 2.73 / 4.46 | 5 |
| `classifier` | 12/15 | 0 | 0.36 / 0.66 | 5 |
| `stop` | 12/15 | 0 | 0.03 / 0.04 | 5 |

| Method | `open` | `changed_obstacle` | `tight_deadline` |
| --- | ---: | ---: | ---: |
| `joint` | 5/5 | 5/5 | 2/5 |
| `diffusion` | 5/5 | 5/5 | 2/5 |
| `classifier` | 4/5 | 5/5 | 3/5 |
| `stop` | 5/5 | 5/5 | 2/5 |

Recorded rule-fallback selections: 0. Neural episodes with verified named-model dispatches: 30/30. Boundary-violation episodes: 0.

The 24-proposal diffusion success difference against the classifier is +0.0 percentage points; the exploratory layout-bootstrap 95% interval is [-20.0, +20.0]. There are 15 paired episodes but only 5 layout clusters.

Among the 10 pairs in which both methods succeed, diffusion minus classifier mean completion time is -1.99 simulation seconds. This conditional timing excludes failures and is not an overall ranking.

For successful clear-scene episodes with one dispatch, median actual minus predicted completion time is +22.52 simulation seconds (n=19). The prediction combines measured search runtime with an analytic maneuver-duration estimate; it is not a calibrated completion probability.

## Interpretation and failure audit

All BasicSim methods complete every mission. Completion times range from
34.95 to 50.50 s, well below even the 85 s deadline. These cases exercise
integration and response to changed geometry, but do not discriminate reliability
under a binding deadline in BasicSim. The 8-, 24- and 48-proposal diffusion
variants all score 25/25, while median inference cost rises from 1.78 to 2.66
and 3.87 ms. Increasing the proposal count has no observed success benefit here.

Diffusion with 24 proposals finishes 1.03 s sooner than the classifier on average
in BasicSim. The simple `early` policy finishes 1.88 s sooner than the classifier
on the same pairs. Thus the observed timing gain also does not establish an
advantage over the strongest measured rule policy.

The CARLA comparison does not show higher completion success for diffusion:
all four policies complete 12 of 15 missions. Diffusion and joint enumeration
each finish two of five short-deadline cases; the classifier finishes three
but also fails one clear-scene mission. Every changed-scene CARLA run completes
after rejecting its initial result. That demonstrates the shared handover guard,
not a learned ability to predict the obstacle insertion.

The classifier costs less inference time than diffusion. The timing difference
between successful missions is conditional on success and includes tracking,
search timing and different selected actions. It cannot isolate a neural
architecture advantage.

The analytic completion forecast is optimistic in CARLA: its median clear-scene
error is +22.52 s among 19 successful, single-dispatch episodes. The failure
log records 12 mission-deadline stops. In the clear-scene classifier failure
on layout 101, the car finishes about 0.206 m from the goal; the trace shows
it still moving during the last ten seconds. Proximity at cancellation is not
evidence that it had been stuck there.

The next controlled test should calibrate maneuver completion times separately
from search times on training layouts, freeze that estimator, and evaluate it
on new layouts with the same policies. This cohort must not become its held-out
evidence. Longer task sequences and independent scene families remain needed
to test an advantage specific to diffusion.

## Implementation checks

A construction probe exposed a CARLA collision-sensor cleanup race. The adapter
now ticks after sensor registration and after owned actors are destroyed, so a
following run sees an empty actor snapshot. Three consecutive real-server
create/close cycles passed. The primary CARLA series started after this fix;
the interrupted setup attempt and earlier pilots remain separate diagnostics.

- Full standalone suite: **552 passed** in 112.59 s; no skipped tests.
- Ruff lint and formatting passed for 261 Python files.
- Repository check: 312 local links; root exports consistent.
- All 260 saved episode outcomes were checked against their raw terminal state,
  deadline, contact/boundary records and final trace timestamp.
- Both series used identical research-source and model hashes. The plotting
  command was added after the timed runs and renders the saved JSON evidence.

Test output is retained in `logs/compute-benchmark-tests-20261205.txt`.
The CARLA server started for this evaluation was stopped after the 60 runs;
its final actor snapshot contained no vehicles, walkers or sensors.
Changes remain local on `research/diffusion-planning`.

## Limits

- One parking family, one car and one flat CARLA pad; five geometry seeds are not five city maps.
- No moving pedestrians, sensor noise or real-car testing in this comparison.
- The model selects one next maneuver; it does not learn multi-skill sequence composition.
- This cohort compares the refined categorical checkpoint with its matched classifier, not the optional completion-guided/adaptive-budget variants.
- Controllers stop at initiation poses before installing solutions. This does not validate moving handovers.
- `joint` updates approach speed during search; neural policies use their selected speed. Rule/network comparisons include this policy difference.
- Five layout clusters and one policy seed are exploratory; no broad statistical superiority claim is supported.
- A zero-width bootstrap interval when every paired result is identical describes this cohort; it does not establish equivalence on other scenarios.
- The same random seed cannot freeze OS scheduling or worker completion timing.
- Ticks are wall-paced while search is pending; other ticks run as fast as the backend permits. Mission deadlines use simulation time, not wall time.
- The inference threshold is checked between operations; it is not a hard real-time guarantee.
- Deadline failures may stop just after the deadline due to discrete ticks and braking; the success threshold is not relaxed.

## Reproduction and evidence

```bash
python tools/check_compute_benchmark.py --simulator carla \
  --output logs/compute-carla-new --layouts 101 102 103 104 105 \
  --methods stop joint diffusion classifier \
  --cases open changed_obstacle tight_deadline

python tools/check_compute_benchmark.py \
  --output logs/compute-basicsim-new --layouts 101 102 103 104 105 \
  --methods early stop compute_only joint diffusion classifier diffusion_8 diffusion_48
```

Use separate, previously nonexistent output directories. The CARLA command
requires an exclusive server and replaces its map; see the
[benchmark guide](../compute-benchmark.md) before running.

Primary local evidence:

- `logs/compute-benchmark-carla-v2-20261205/` — 60 CARLA episodes.
- `logs/compute-benchmark-basicsim-20261205/` — 200 BasicSim episodes.

Each directory contains the pre-run protocol, checkpoint/source hashes, a source
archive, calibration samples, per-episode traces and a complete summary.
Both series passed the final source and checkpoint immutability checks.
The [JSON evidence](compute-benchmark-20261205.json) copies protocols, summaries,
failure diagnostics and trace hashes. It also captures dependency versions and core
Python-file hashes after the runs; that supplemental snapshot is not a pre-run
core immutability check. Raw traces remain local, outside release archives.

![Success by method and condition](compute-benchmark-20261205.png)

[Vector figure](compute-benchmark-20261205.pdf)

![Selection latency by method](compute-benchmark-20261205-latency.png)

Latency markers show empirical quantiles, not confidence intervals.

[Vector latency figure](compute-benchmark-20261205-latency.pdf)

To rebuild the figures from the JSON evidence:

```bash
python tools/plot_compute_benchmark.py \
  docs/validation/compute-benchmark-20261205.json \
  --output logs/compute-figures/comparison
```
