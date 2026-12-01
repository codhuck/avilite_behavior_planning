# Adaptive mission checks — 30 November 2026

These results were collected from the local `main-plugin` checkout on `main`,
using the AVLite development core in the parent directory and Python 3.10 in
`avlite-carla`. They are local results, not a completed GitHub CI run.

## Task-level experiment

The mission has two required goals: drop off and park. It starts after a common,
uninformative primary-attempt failure. Four persistent conditions represent a
local obstruction, shared access closure, solver limitation and unreliable view.
The planner receives observable reports, not the episode condition.

Both regimes use 800 labelled training episodes and 200 evaluation episodes
(50 seeds × four conditions) per method. Training and evaluation namespaces are
separate. Each method receives the same action-keyed random outcomes. The
independent control preserves all action marginals, the hypothesis family,
training size and evaluation size, but makes conditions uninformative.

| Method | Related failures | Independent failures |
| --- | --- | --- |
| Fixed execution order, no inspections | 99/200 (49.5%) | 88/200 (44.0%) |
| Search using independent estimates | 101/200 (50.5%) | 93/200 (46.5%) |
| Search using learned shared beliefs | 131/200 (65.5%) | 93/200 (46.5%) |
| Search given generating likelihoods | 133/200 (66.5%) | 93/200 (46.5%) |

The last method knows outcome distributions but does not know the hidden
condition of an evaluation episode. It is a model-based reference, not an oracle
that reveals the correct action.

The paired learned-minus-independent difference is **15 percentage points** in
the related-failure regime. A seed-block bootstrap with 2,000 resamples gives a
95% percentile interval of **10.5–19.0 points**. In the independent regime the
observed difference is zero. This does not establish equivalence on other data.

Mean elapsed task time in the related-failure regime was 4.67 units for learned
beliefs and 3.98 for independent estimates. Diagnosis consumes time; higher
completion here does not mean faster individual runs. The maximum search size
observed across these campaigns was 3,297 states, below the 50,000-state limit.

Artifacts in this checkout:

- `logs/adaptive-missions-20261130/correlated-final/{model,report}.json`
- `logs/adaptive-missions-20261130/independent-matched/{model,report}.json`

Logs are ignored by Git. Reproduce with the commands in
[adaptive missions](../adaptive-missions.md); output names can differ.

## Physical integration

`tools/check_adaptive_parking.py` used the existing AVLite executor, controller,
BasicSim vehicle dynamics, approach mission and parking planner. At the stopped
approach pose, `AdaptiveMissionTask` took ownership and selected parking skills.

| Case | Result | Body collisions | Drivable-area violations |
| --- | --- | --- | --- |
| Perpendicular forward | COMPLETE | 0 | 0 |
| Perpendicular reverse | COMPLETE | 0 | 0 |
| Parallel | COMPLETE | 0 | 0 |
| Occupied first target, then forward into another bay | COMPLETE | 0 | 0 |

The recovery trace records `try_occupied: failure` followed by `park: success`.
Final completion checks body containment, pose error and standstill in both the
perception state and world bridge. The report and per-step poses are in
`logs/adaptive-missions-20261130/parking/report.json`.

This checks physical skill execution and recovery, using simulator obstacle
observations. Its one-condition prior is hand-specified. It does not validate the
learned four-condition model in a physical driving mission.

## Regression coverage

The new tests cover shared-belief updates, model persistence and invalid data,
whole-mission prerequisites, diagnostic value under deadlines, bounded search,
stale feedback, invalid clocks, cancellation failure, task disable/world changes,
unknown occupancy and physical parking. Ruff lint and formatting cover the plugin.

Final local result: **425 passed in 62.91 seconds**, with no skipped tests.
`ruff check .`, `ruff format --check .` and `git diff --check` passed.

Run the complete plugin suite with:

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  MPLBACKEND=Agg python -m pytest --rootdir=.. --import-mode=importlib -q tests
```

The community workflow also runs both task-level regimes and the physical parking
command, saving reports as artifacts. That workflow has been edited locally and
has not been submitted or run on GitHub for this change.

## Interpretation

The controlled results support testing shared failure estimates further. They do
not establish a novel research method: Bayesian belief updates and contingent
planning are established techniques. Hypotheses are supplied, training labels are
known, and the experiment assumes a persistent condition with conditionally
independent reports. The identical primary failure is an initial condition, not
a physically simulated failed approach.

No new CARLA or real-camera results are claimed. Unseen maps/causes, changing
conditions, perception-derived diagnoses and an end-to-end physical multi-goal
mission need separate evaluation. Low-level vehicle safety is supplied by the
existing execution and parking checks, not by the learned completion probability.
