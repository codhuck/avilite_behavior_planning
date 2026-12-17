# Mission suffix planning — 5 December 2026

This report covers the implementation on `research/diffusion-planning`. The result supports continued investigation of observation-consistent mission repair; it does **not** establish that diffusion is superior to autoregressive proposals or search. No new CARLA mission-level run is included.

## Protocol

The primary study uses 24 task graphs and four matched outcome worlds per graph in each of four cohorts: 384 paired worlds and ten methods, or **3,840 executions**. The `train` cohort label means fresh instances from the known graph family, not training examples. The held-out family changes prerequisite combinations while keeping nine task roles. Correlated and independent regimes have matched per-action marginals.

The final cohort uses seed namespaces 90000/100000, after the retained-backup mechanism was implemented. Checkpoints were selected on validation loss. All proposal methods use a ceiling of 16 candidates and a 250 ms selection cap. The exact reference instead has a 100,000-state cap and is not latency matched. Outcomes are synthetic skill reports executed through the native AVLite TaskRunner; they are not vehicle dynamics.

The training dataset uses 2,000 task contexts and separate validation contexts. The latent outcome model uses 2,048 matched training rows and 512 validation rows; EM selected four components without hidden-condition labels. Both neural proposal models use identical sequence targets and three training seeds. Model and source hashes are recorded in the accompanying JSON; these records are provenance, not a claim of preregistration.

## Primary results

Cells are completed missions out of 96. Every required service must be verified before the deadline.

| Method | Known family, shared failures | New prerequisites, shared failures | Known family, independent | New prerequisites, independent |
| --- | ---: | ---: | ---: | ---: |
| Fixed order | 28 | 41 | 28 | 35 |
| Independent outcome model | 51 | 51 | 38 | 46 |
| Random + recourse | 55 | 52 | 35 | 44 |
| Heuristic beam + recourse | 52 | 49 | 35 | 43 |
| Autoregressive + recourse | 60 | 51 | 35 | 44 |
| Diffusion + recourse | 60 | 50 | 38 | 46 |
| Diffusion without recourse | 52 | 45 | 37 | 40 |
| Diffusion without online repair | 43 | 43 | 33 | 47 |
| Diffusion without retained backups | 60 | 50 | 37 | 46 |
| Exact reference (state cap) | 61 | 51 | 36 | 46 |

Diffusion completes 194/384 worlds; AR completes 190/384. This small aggregate difference is not evidence of a robust diffusion advantage. Random proposals also remain competitive. The new-prerequisite/shared-failure cohort has 50 diffusion successes, versus 51 for AR and 52 for random proposals.

![Mission completion and graph-cluster bootstrap intervals](mission-suffix-20261205.png)

Intervals in the figure resample task graphs, keeping their worlds together. The paired intervals below apply to differences in completion rate, in percentage points. They are exploratory 95% intervals without multiple-comparison adjustment.

| Cohort | Diffusion minus AR | 95% interval | Diffusion minus no recourse | 95% interval |
| --- | ---: | --- | ---: | --- |
| train/correlated | +0.0 | [-7.3, +7.3] | +8.3 | [-1.0, +17.7] |
| heldout/correlated | -1.0 | [-7.3, +4.2] | +5.2 | [-4.2, +14.6] |
| train/independent | +3.1 | [+0.0, +6.2] | +1.0 | [-2.1, +4.2] |
| heldout/independent | +2.1 | [-2.1, +6.2] | +6.2 | [+0.0, +12.5] |

The direction of the recourse ablation is encouraging, but most of these intervals include zero. It would be premature to claim a general benefit from learned dependencies, retained backups or diffusion based on these counts alone.

## Latency and failures

Diffusion selection p95 is 11.8–14.3 ms across cohorts on this machine. No latency-limited method recorded an execution error. The exact reference has p95 of about 195 and 326 ms in the correlated cohorts, but about 5–6 ms in independent cohorts: diffusion is not uniformly faster.

The exact reference exhausted its state budget in four worlds of held-out graph 100020. All four are retained as failures in the primary table. A separate audit with a 1,000,000-state cap explored 104,603 states at the initial decision and completed three of them; the fourth was blocked with no feasible continuation. With those reruns the reference would score 54/96 rather than 51/96 in that cohort. This is a higher-budget audit, not a replacement for the original comparison.

The retained-backup value was available in 382/384 diffusion worlds. No checked lower-bound assertion failed. This checks policy retention under the finite model; it is not a real-world safety guarantee.

## Training seeds and candidate budget

These runs reuse the same paired worlds. They are sensitivity analyses, not additional independent test scenarios. Values follow the four-cohort order in the primary table.

| Training seed | Diffusion successes | AR successes |
| --- | --- | --- |
| 7101 | 60, 50, 37, 44 | 54, 51, 35, 46 |
| 7102 | 60, 50, 38, 46 | 60, 51, 35, 44 |
| 7103 | 55, 52, 34, 45 | 57, 51, 35, 47 |

Diffusion does not dominate AR across seeds.

| Method, four-candidate ceiling | Successes by cohort |
| --- | --- |
| Diffusion + recourse | 54, 49, 37, 35 |
| Autoregressive + recourse | 56, 48, 38, 41 |
| Random + recourse | 55, 51, 39, 40 |
| Diffusion without recourse | 41, 40, 30, 34 |
| Diffusion without retained backups | 50, 48, 34, 36 |

At four candidates, retaining an old policy helps in some cohorts and hurts realized completion in another; the model-value lower bound is not a guarantee of higher finite-sample success. Diffusion p95 selection is approximately 4–5 ms in this sensitivity run.

## Physical AVLite integration

Eight missions ran through native PlanningBasicSim, its executor, vehicle controller and verified skill adapters on two new surveyed layouts. All eight completed with zero recorded collisions and zero boundary violations. They exercise local occupancy, shared access blockage, blocked near parking and temporary access. On layout A the selected services were respectively B/N, C/F, B/F and C/F; layout B chose C/F in all four cases.

The physical outcome model was fitted from 16 matched checkpoints in an earlier physical training archive. The sequence actor was transferred without physical fine-tuning. Conservative declared task costs were scaled with the layout. Verified services require standstill, vehicle containment, heading and dwell conditions. These eight runs check integration, not neural superiority or calibration of completion probabilities.

The first physical development run completed 4/8: the other four requested inspections outside the 45 m observation range. The adapter now masks unavailable inspections using public pose and surveyed target geometry; unknown observations remain blocking. The failed run and the intermediate successful rerun remain in local logs. They must not be pooled with the final eight as independent scenarios.

## Development results and limitations

An earlier development cohort gave 77/96 and 57/96 diffusion successes in the two correlated cohorts, compared with 55/96 and 48/96 without recourse. That more favorable result motivated the final study, but it is not the final result and is not pooled with it. The final cohort is less favorable, as shown above.

The implemented actor has nine fixed task roles. Costs are fixed, repairs happen at verified skill boundaries, and observations are synthetic reports or range-limited geometric checks. There is no new mission-level CARLA evaluation, camera-based inference of shared causes, arbitrary-size graph transfer, uncertain-duration integration or repair during a moving skill. Earlier CARLA traffic experiments test separate components and cannot close these gaps.

The defensible contribution candidate is a mission-repair mechanism combining learned shared outcome dependencies, continuations selected after observable reports, and retention of the previous fallback. Each ingredient has prior work; the method note identifies those connections. Current evidence does not justify a claim of a publication-ready diffusion breakthrough.

## Verification and artifacts

**576 tests passed**, including 13 focused tests of the new module. Fixtures reject hidden-state clairvoyance, check report-conditioned value, frozen prefixes, missing outcome handling, unavailable actions, budgets, retained-backup bounds and native task execution.

- [Machine-readable results, protocols and hashes](mission-suffix-20261205.json)
- [Vector figure](mission-suffix-20261205.pdf)
- [Method and related work](../research/mission-suffix-method.md)
- [Training, reproduction and adapter guide](../mission-diffusion.md)

Local raw artifacts are under `logs/mission-recourse-final/`, `logs/mission-recourse-budget4/`, `logs/mission-recourse-seed-7101/` through `7103/`, and `logs/mission-recourse-physics/`. Earlier development logs are under `logs/mission-suffix-final-v3/` and `logs/mission-suffix-physics-v1/`. The aggregate JSON preserves the main summaries and hashes; raw logs are workspace artifacts and are not implicitly part of a release.

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 OPENBLAS_NUM_THREADS=1 python -m pytest --rootdir=.. --import-mode=importlib -q tests --tb=short
```
