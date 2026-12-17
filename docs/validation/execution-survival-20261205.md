# Execution-time forecasts in CARLA — 5 December 2026

The progress-aware duration model predicts completed maneuvers more accurately than
its age-only ablation on five fresh geometries. It is overconfident under a hidden
actuation change. Survival guidance improves some deadline outcomes, but the small
paired sample does not establish superiority of diffusion. The execution-clock
heuristic worsens the pooled likelihood and is not recommended for control.

## Protocol

- Branch: `research/diffusion-planning`.
- CARLA server/client 0.9.16; Audi A2, generated OpenDRIVE parking pad, 50 ms ticks.
- 75 completed episode records: layouts 301–305 × three conditions × five selectors.
- Same controller, parking search, collision checks and observations in every method.
- Frozen categorical diffusion/classifier checkpoints; frozen duration models trained
  on layouts 101–103 and selected on 104. Layout 105 is retrospective development.
- Pilot layout 300 informed the clock heuristic. The slowdown family is not unseen;
  evaluation geometry is new. The evaluation outcomes were not used for tuning.
- Conditions: clear/120 s, clear/85 s, and throttle scale 0.55 from time 30 s/120 s.
  The actuation schedule is hidden from selectors and forecasters.
- Observations are simulator geometry/localization. This is not sensor validation.
- Every method has the same online duration observer. The clock does not change motion.
- No continuation reserve is used in this cohort; this is one parking task.

Before execution, the runner saved the protocol, source archive and checkpoint hashes.
After 57 records its process exited with code 143, without a Python exception.
The cause was not established. The dedicated server was restarted; a recorded helper
continued with record 58 using the original protocol and runtime calibration.
All 57 completed records were retained. The incomplete in-flight attempt at
layout 304 / slowdown / exact enumeration has no task outcome and was restarted.
No failed completed episode was discarded or replaced. Models and decision sources
were unchanged throughout the two segments. The restart is a timing limitation.
`summary.json` records `complete`, `sources_unchanged` and `models_unchanged` as true.
CARLA was stopped after the series.

## Mission outcomes

| Selector | Clear / 5 | Short deadline / 5 | Slowdown / 5 | Total / 15 | Median selection ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Diffusion | 5 | 2 | 0 | 7 | 2.694 |
| Classifier | 5 | 2 | 0 | 7 | 0.342 |
| Diffusion + survival | 5 | 3 | 0 | 8 | 2.876 |
| Classifier + survival | 5 | 4 | 0 | 9 | 0.542 |
| Exact survival enumeration | 5 | 3 | 0 | 8 | 0.489 |

All 75 episodes were free of recorded contacts and boundary violations. There
were no rule fallbacks. Every dispatch matched its requested selector. All failures
were deadline failures; a safe stop remains a failed mission.

Against the plain classifier, guided diffusion gains 1/15 completions: +6.7 percentage
points, layout-bootstrap 95% interval [-13.3, +26.7]. Guided classification gains
2/15: +13.3 points, interval [-13.3, +33.3]. These intervals include zero. There are
only five independent geometry clusters, not 75 independent scenes. Selection
latencies exclude checkpoint loading and low-level control. No architecture wins
are established by these counts.

## Forecast accuracy

Forecasts are evaluated on the same 1,348 recorded landmarks from all 75 episodes.
Each episode has total weight one. Deadline terminations are right-censored.
There were no competing-failure exclusions in this cohort.

| Condition | Model | Censored NLL ↓ | Completed-only MAE, s ↓ | Completed-only p90 coverage |
| --- | --- | ---: | ---: | ---: |
| open | age_only | 4.063 | 10.00 | 99.8% |
| open | progress | 2.676 | 1.79 | 94.6% |
| open | progress_clock | 5.560 | 10.01 | 69.5% |
| tight_deadline | age_only | 2.526 | 9.99 | 100.0% |
| tight_deadline | progress | 1.539 | 1.68 | 95.3% |
| tight_deadline | progress_clock | 2.039 | 4.48 | 65.4% |
| slowdown | age_only | 3.190 | — | — |
| slowdown | progress | 4.679 | — | — |
| slowdown | progress_clock | 3.322 | — | — |
| all | age_only | 3.260 | 9.99 | 99.9% |
| all | progress | 2.965 | 1.75 | 94.8% |
| all | progress_clock | 3.640 | 8.03 | 68.0% |

The progress model reduces completed-only MAE from 10.00 to 1.75 seconds.
This statistic excludes the 36 failed missions and cannot be presented as an
error bound for all attempts. None of the slowdown maneuvers completes, so that
condition has no uncensored MAE or coverage estimate.

The narrow progress model is overconfident under slowdown: its censored NLL is
4.679 versus 3.190 for the broader age-only model. Clock correction reduces this
particular loss to 3.322 but harms clear-scene predictions. Pooled clock minus
progress NLL is +0.675 (layout-bootstrap 95% interval [+0.181, +1.300]); higher is
worse. The clock remains a diagnostic ablation and is not an accepted improvement.

The JSON also contains horizon Brier scores with known/unknown label counts.
They exclude unidentifiable labels after censoring and are not IPCW-adjusted
population scores. Coverage and errors above condition on completion.

![Remaining-time forecasts for the first declared geometry](execution-survival-20261205.png)

[Vector figure](execution-survival-20261205.pdf). The dashed curve is observed
remaining time only for a completed episode. For a timed-out episode it is a
lower bound on the unknown remaining duration. The first declared geometry and
plain diffusion policy were selected before inspecting these plots.

## Interpretation for the paper

The supported result is that observed execution progress helps predict time in
the nominal domain. Generalization to changed dynamics remains unsolved. A duration
model alone cannot rescue a task already committed to an infeasible continuation.
The useful next experiment is whole-mission suffix repair before a commitment
removes the last feasible backup, compared with belief-space search using the
same duration information. Diffusion must be tested against that strong comparator.

Time uncertainty and diffusion replanning already have prior art. The
[mission-recoverability proposal](../research/mission-recoverability.md) names the
overlap and the implementation gaps. This report is not proof of a new method.

## Reproduction and artifacts

```bash
python tools/check_compute_benchmark.py --survival-study --simulator carla \
  --output logs/execution-survival-new
python tools/analyze_execution_survival.py \
  --input logs/execution-survival-new \
  --output docs/validation/execution-survival-new
```

The output directory must be new. The analysis checks forecast hashes and rejects
incomplete cohorts. Full instructions and domain limits are in
[execution survival](../execution-survival.md).

- [Machine-readable evidence](execution-survival-20261205.json): every outcome,
  per-episode scores, source/model/raw-report hashes, intervals and resumption record.
- Local raw records: `logs/execution-survival-fresh-20261205/`.
- Pilot: `logs/execution-survival-pilot-20261205/` (two deadline failures).
- Duration fitting provenance: `models/execution_survival/training.json`.
- The original source snapshot and resume helper are retained with the raw cohort.

After collection, the optional reserved-time fallback was hardened and tested:
a fallback cannot spend time reserved for a later task. That branch was not
exercised in this cohort (reserve zero, no fallbacks). Final selection-time
accounting now also includes post-selection checks. The latency table describes
the archived cohort code, not a fresh timing run of that final accounting change.
Analysis export was subsequently extended with provenance and per-panel legends.

## Final repository checks

- 561 tests passed in 118.28 seconds; no tests skipped.
- Ruff lint and formatting passed (269 Python files).
- Repository checks passed: 326 local documentation links and consistent root exports.
- `git diff --check` passed.
- No commit or push was made; work remains on `research/diffusion-planning`.

An earlier full test process was also terminated with exit 143 before reporting a
result. The complete suite was rerun from the beginning and produced the result
above; the interrupted attempt is not counted as a pass.
