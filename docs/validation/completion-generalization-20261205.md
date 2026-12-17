# Fresh completion data and ensemble evaluation — 5 December 2026

The new models reduce average probability error on this cohort, but the ensemble
does not beat the single network trained on the same data. All five execution
policies have the same mission completion rates. These results do not establish
a diffusion-planning advantage. [Machine-readable results](completion-generalization-20261205.json)
include artifact digests, split counts, model metrics and source hashes.

## Changes from the first experiment

- Freeze 48 new geometries and deadline margins before execution, seed 8127.
- Collect all eight forced actions per geometry: 384 native AVLite attempts.
- Preserve unsuccessful and occupied cases, validate complete action groups,
  and reject inconsistent contexts or split leakage before fitting.
- Add a three-member completion ensemble, training-only normalization,
  regularization, validation-selected checkpoints and temperature calibration.
- Retain both the previous network and a single network trained on the new data.
- Fit budget tables using five sampler seeds per validation geometry and budget,
  recording independent group counts separately from repeated samples.
- Stop on model inference overruns instead of dispatching a stale rule fallback.

## Data and supervision

The split is 24/12/12 geometry groups, or 192/96/96 actions. Successful-action
counts are 104/64/60. Every action is executed from its fixed initial state, with
no recovery by another action relabeled as success. No artificial worker delay
was injected. Physics step is 0.1 s, with wall pacing while search is outstanding.
Observations are static polygons, not camera or LiDAR data.

Deadlines use the fastest nominal completion plus a preselected margin. All 12
validation groups now contain admissible actions, versus two in the first study.
This changes the experimental distribution; comparing error rates across those
two datasets would not measure improvement. The comparisons below use the same
96 new test actions for every model.

Only nine of the 48 groups have mixed success labels across their eight actions
(four training, four validation, one test). The other groups succeed or fail for
all eight actions. This is a substantial limit: much of the prediction task is
geometry feasibility, rather than discrimination between computation/motion
choices. The test group split stays fixed; no post-result rebalancing was used.

## Probability estimates on new test actions

| Predictor | Accuracy | Brier score, lower is better |
| --- | ---: | ---: |
| Previous completion network | 70.83% | 0.2855 |
| Single network trained on fresh data | 75.00% | 0.1225 |
| Three-member ensemble on fresh data | 75.00% | 0.1274 |
| Constant training success frequency | 62.50% | 0.2413 |

The ensemble uses initialization seeds 7201–7203. Validation selected epochs
156, 220 and 367, and temperature 1. Input normalization uses training data only.
The members share the same dataset: they are not independent data replications.
The ensemble test ECE is 0.2195 versus 0.1813 for the fresh single network.

Paired bootstrap intervals resample 12 geometry groups, with 2,000 draws:

| Ensemble minus comparator Brier error | 95% group-bootstrap interval |
| --- | ---: |
| Previous network | [-0.3255, 0.0125] |
| Fresh single network | [-0.0453, 0.0549] |
| Constant training frequency | [-0.2027, -0.0254] |

The first two intervals include zero. Lower average error is not enough to claim
statistical superiority over either network with these small data. Raw prediction
metrics include deadline extrapolation: 80/96 actions fall inside the old model's
deadline range and 88/96 inside the new models' range. Execution disables guidance
outside that range. Disagreement among members is logged, not treated as a
calibrated confidence bound.

## Native execution

Five methods each ran all twelve test geometries (60 runs). Each then ran six
two-candidate tasks (30 runs). The latter pair adjacent test records in their
saved order, with entries at 4 and 13 m, initial speed 2 m/s and a 50 s deadline.
Pairing does not inspect their outcomes. These composites reuse the test
geometries; they are not additional independent geometry samples.

All methods use the same observations, solver, controller, retry logic and
stopped handover. Physical evaluation used sampler seed 41; method order rotates
across scenes. The ensemble is the completion head for all guided methods.

| Method | Single candidate | Two candidates | Composite search dispatches |
| --- | ---: | ---: | ---: |
| classifier | 8/12 | 6/6 | 7 |
| diffusion | 8/12 | 6/6 | 10 |
| guided_classifier | 8/12 | 6/6 | 7 |
| guided_diffusion | 8/12 | 6/6 | 8 |
| adaptive_diffusion | 8/12 | 6/6 | 8 |

All 90 runs recorded zero collisions and zero boundary violations. The 20
unsuccessful single-candidate runs remained blocked; their failures are retained
in the denominator. At least one collected action succeeded in only eight of
the twelve individual test groups. This is a best-observed-action reference for
that finite collection, not proof that the other geometries are impossible.

Completed single-candidate tasks average 30.03 simulated seconds for every method;
two-candidate tasks average 29.98 s. Guided diffusion used eight composite search
dispatches versus ten for unguided diffusion, but the classifier used seven. A
small reduction in calls in this one-seed suite does not establish a general gain.

Adaptive diffusion used two reverse transitions and eight samples on all 22
in-support dispatches across both suites. Two single-candidate dispatches were
outside deadline support and explicitly used unguided 12-transition sampling.
All nominal budget sizes had the same measured completion utility on validation;
the table therefore favors the cheapest. Meaningful state-dependent adaptation
has still not been demonstrated.

Raw traces remain in `logs/usability-fresh-20261205`,
`logs/completion-transfer-20261205` and `logs/completion-composite-20261205`.
The frozen compact collection and both new model directories are distributed.
The original model remains unchanged. See [the protocol guide](../completion-generalization.md)
for reproduction commands.

## Next experiment

The next cohort should introduce materially different search costs and multiple
viable task continuations, with time limits that make action choice matter.
Its distribution and group split must be fixed before evaluation; this test set
should not become a tuning set. Separate CPU-load measurements, different map
families and dynamic observations are still needed. No CARLA sensor or physical
PIX Robo-EV validation was performed in this stage.


## Repository checks

The final suite passed 540 tests in 107.00 seconds. Ruff lint and formatting
checks passed, and the repository checker resolved 285 local links and verified
root exports. The release archive includes the frozen data, both new checkpoints,
budget tables and reports; raw local logs are excluded.
