# Completion-guided diffusion: 5 December 2026

This stage adds a full-action completion predictor, guidance of the categorical
reverse process, and a finite inference-budget table. It establishes execution
and reproducibility, not a performance advantage. Machine-readable results and
source/model digests are in [the companion report](temporal-diffusion-20261205.json).

## Measured training targets

Forty geometry groups each contributed all eight forced actions (two search
efforts, two approach speeds and move/wait). All 320 attempts used native AVLite
physics, controller and a separate parking-search process; no latency was injected.
The collection used a 0.1 s physics step. A failed action was not rescued by a
retry and then labeled successful. The split was 24/8/8 geometries, giving
192/64/64 train/validation/test attempts. Success counts were 77/16/32.

Two earlier collection attempts were discarded, including one whose ordinary
joint scheduler altered the forced approach speed. Only the corrected collection
in `logs/usability-20261205/data-v3` supplied the distributed outcome records.
Raw traces remain local. Model metadata and budget calibration identify the
frozen records by SHA256. Collection-source hashes were added to the collector
after this collection and are not retroactively attributed to these records.

The completion model is a 22-input, 16-hidden-unit tanh network, trained with
seed 7201. Validation selected epoch 227 and temperature 0.5. NumPy probability
export error was below 1.5e-7.

| Split | Attempts | Accuracy | Brier score | ECE |
| --- | ---: | ---: | ---: | ---: |
| Train | 192 | 99.48% | 0.0062 | 0.0241 |
| Validation | 64 | 100% | 0.0035 | 0.0213 |
| Test | 64 | 71.88% | 0.2504 | 0.2814 |

The test Brier score is only slightly better than the training-prior predictor
(0.2598). Validation accuracy does not imply generalization: test calibration is
poor. These are correlated actions within eight test geometries, not 64
independent scenes. No test-label-based refitting was performed.

An offline replay selected among the eight already measured actions of each
test group. Classifier, diffusion and their guided versions all selected a
successful outcome in 3/8 groups. This is not a new closed-loop experiment and
does not show improvement from completion guidance.

## Budget calibration

The final table uses measured full-action outcomes from validation only.
Six of eight validation groups had no nominally admissible action under the
shared deadline/stopping mask; they were excluded from budget fitting and counted.
All four candidate budgets selected successful actions in the two remaining
groups. Consequently the table chooses the cheapest measured budget, rather
than demonstrating meaningful adaptation to decision difficulty. Empty entropy
bins use pooled measurements. Near-identical entropy quantiles revert to fixed
bins to avoid decisions based on floating-point noise.

The completion model's training deadlines span 28–55 seconds. Outside that range,
the scheduler explicitly disables guidance and adaptive budgeting, records an
unguided source, and retains deadline and motion checks. This is a narrow support
check, not a general detector of unfamiliar scenes.

## Native AVLite integration

Four fixed regression fixtures were run with six methods, deadline 55 s, physics
step 0.05 s, static polygon observations, and no injected delay. The methods share
solver, controller, failed-search exclusions and stopped handover checks. These
fixtures are integration checks, not an independent generalization benchmark.

| Method | Completed | Mean simulated mission time, s |
| --- | ---: | ---: |
| joint | 4/4 | 28.63 |
| classifier | 4/4 | 28.31 |
| diffusion | 4/4 | 28.65 |
| guided_classifier | 4/4 | 28.31 |
| guided_diffusion | 4/4 | 28.65 |
| adaptive_diffusion | 4/4 | 28.38 |

All 24 runs recorded zero collisions and zero boundary violations. The guided
diffusion mode dispatched four decisions with 12 transitions and 24 samples.
Adaptive mode dispatched five decisions with two transitions and eight samples;
all chains reached diffusion time zero. Guided classifier used no reverse steps.
No new-mode dispatch in this suite used a rule fallback or out-of-support mode.
Raw per-tick reports are in `logs/usability-20261205/final-fixtures`.

Tests ran on the same host, so this suite is not an isolated latency benchmark.
The earlier 110-second suite used preliminary artifacts and is excluded from
these final results; its files remain local for traceability.

## What is not established

The data still cover a small forward-parking domain, static geometric observations
and a narrow natural runtime range. The model has only one training seed. The
budget table needs many more admissible and genuinely difficult validation groups.
New maps and fresh test groups are needed before further model selection.
No CARLA sensor transfer or physical PIX Robo-EV execution was tested here.
