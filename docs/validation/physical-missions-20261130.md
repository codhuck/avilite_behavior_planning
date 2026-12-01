# Physical mission recovery — 30 November 2026

This study executes drop-off and parking missions through AVLite. It extends the
earlier [abstract task experiment](adaptive-missions-20261130.md), whose success
counts must not be presented as physical-driving results.

## Setup

- Two training layouts, eight initial failure checkpoints per layout and regime.
- Six physical continuations from each checkpoint: B→N, B→F and C→F, immediately
  or after a 20-second wait. Total: **192 training branches** across both regimes.
- Two held-out layouts, eight worlds per layout, five methods and three deadlines.
  Total: **480 evaluation runs**. There are 16 test worlds per regime, not 480
  independent worlds.
- `PlanningSyncExecuter`, `PlanningBasicSim`, `ParkingController`, native skill
  and recovery tasks; 0.1-second simulation steps and 2 m/s maximum target speed.
- Range-limited occupancy derived from simulator geometry and simulated localization. No RGB model,
  LiDAR processing, CARLA server or physical vehicle in this experiment.

Maps share a one-way mission structure. Test layouts change scale, branch spacing,
orientation and origin. Their names are excluded from model fitting. This is
transfer within a surveyed layout family, not arbitrary-map generalization.

The correlated and independent arms have equal per-resource failure marginals.
The independent arm shuffles resource schedules separately. All methods within an
arm drive the same physical worlds under the same limits. The topology-aware
reference knows common approaches and fits resource priors from the same observed
training outcomes; it is not given test-world obstacle schedules.

The joint model is fitted from counterfactual outcome vectors without cause labels.
Its mixture with the topology model is selected only on held-out **training**
layouts. Selected joint weights were 1.0 for correlated failures and 0.75 for
independent failures. This regularization did not remove every observed weakness.

The deadline sweep was added after an initial 100-second pilot. These results are
exploratory; the sweep is not a preregistered independent confirmation experiment.

## Complete missions before the deadline

Each cell is completed missions / 16 test worlds. All six rows use the final
policy revision. Training branches were collected physically in the preceding
run; checkpoint identities were replayed and checked before reuse. The motion,
observation and branch-completion code did not change between these two runs.

| Failure regime | Budget | Fixed order | Independent | Topology-aware | Joint, raw | Joint, regularized |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Correlated | 75 s | 6/16 | 7/16 | 7/16 | 7/16 | 7/16 |
| Correlated | 100 s | 14/16 | 14/16 | 14/16 | 14/16 | 14/16 |
| Correlated | 130 s | 14/16 | 14/16 | 14/16 | 14/16 | 14/16 |
| Independent | 75 s | 9/16 | 9/16 | 9/16 | 9/16 | 9/16 |
| Independent | 100 s | 13/16 | 13/16 | 13/16 | 11/16 | 11/16 |
| Independent | 130 s | 13/16 | 13/16 | 13/16 | 13/16 | 13/16 |

The learned policy does **not** outperform the topology-aware reference here.
At 100 seconds with independent failures it completes two fewer missions. The
paired difference is −12.5 percentage points, with a 95% paired bootstrap interval
of [−31.25, 0]. At 75 seconds with correlated failures it exceeds fixed order by
6.25 points, but the interval [−12.5, 25] includes zero.

Reports include Wilson intervals per method and paired bootstrap intervals over
complete (layout, seed) pairs. With only two layouts these do not measure uncertainty
over a population of new maps. A [0, 0] paired interval means identical outcomes
in these particular pairs, not proof that two methods are equivalent generally.

There were **zero sampled body collisions and zero drivable-area violations** in
the 192 training branches and 480 evaluation runs. Both successful and failed
missions are included in that audit. These checks do not prove continuous-time
safety or robustness to new sensor conditions.

![Completion counts](figures/physical-missions-20261130/completion.png)

## Earlier-decision credit

The failed trace successfully drops off at C, then cannot return to N's one-way
approach. Physical prefix replays show that changing the drop-off to B completes
the same contract. Changing only the parking decision after C does not. The audit
identifies decision 0 as the last recoverable point within the supplied alternatives.

Changing the terminal requirement to F makes the same C drop-off compatible with
the mission. Separate goal-change runs also keep the world fixed while changing
the requested parking area; the task changes its initial continuation and timing.
On `test_hospital`, N selects **wait → B → N**, whereas F selects **C → F immediately**.
Both complete within the same 100-second budget. On `test_station`, both goals
retain B and waiting, but select the requested parking area. All four runs succeed.

A logistic risk model is trained on 16 labelled decisions from eight training
cases and classified all 16 decisions in eight held-out-layout cases correctly.
Results and individual replay traces are saved with the study. This is a small designed
geometry problem; a one-way feasibility rule can identify the same failure. The
classifier remains an offline/advisory model, not a replacement for that rule.

![Recorded earlier-decision trajectories](figures/physical-missions-20261130/early-decision.png)

The dashed line marks the one-way approach to N. Curves are recorded vehicle
poses expressed in surveyed coordinates; they are not ideal path renderings.

## Passenger-response experiment

Both variants encounter the same blocked shared entrance and near parking area.
The requested contract initially permits B and N. A proposal may change the stop,
parking area or deadline. The production task holds the vehicle until an explicit
simulated passenger reply, then revalidates the proposal against current evidence.

The comparison uses two held-out layouts and response delays of 0, 15 and 35
seconds. One variant budgets for the delay; the other deliberately commits to an
offer calculated as if the reply were immediate. The latter is an ablation in a
separate test executor, not an option for bypassing the production acceptance check.

| Reply delay | Delay-aware completed | Immediate-reply assumption completed |
| --- | ---: | ---: |
| 0 s | 2/2 | 2/2 |
| 15 s | 2/2 | 1/2 |
| 35 s | 2/2 | 0/2 |
| Total | **6/6** | **3/6** |

The additional refusal run ends `CANCELLED`, changes no contract and dispatches
no continuation. All response and terminal-goal runs have zero sampled collisions
and drivable-area violations.

Expiry, refusal, stale IDs and changed evidence have separate automated tests.
No real passenger was involved and no messages were sent. The claims concern
execution after a scripted reply, not user preference or usability.

## Verification and reproduction

The full plugin suite passed **454 tests**, including 29 new mission tests.
The documented programmatic example also ran to `COMPLETE` with verified drop-off
and parking. Ruff checks, formatting and whitespace checks passed.

The run used Python 3.10.22, NumPy 2.2.6, SciPy 1.15.3, Shapely 2.1.2 and the local
AVLite development core at `d631c091d27eaf84b7bb033b24279cb287ac1f99` with existing
working-tree changes. Source hashes, not that commit alone, identify this core.
The new mission suite has not been rerun against the clean pinned upstream core
in this session. The workflow defines that check; no remote CI result is claimed.

From the plugin checkout:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg \
python tools/check_mission_recovery.py \
  --episodes 8 --regime both --budgets 75 100 130 --extensions \
  --output logs/physical-mission-reproduction

PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
python -m pytest --rootdir=.. --import-mode=importlib -q tests
```

Local final artifacts are in `logs/physical-mission-verified-20261130/`:

- `correlated/` and `independent/`: world manifests, physical training branches,
  fitted models, all decisions and evaluation reports.
- `extensions/credit/`: matched earlier-prefix replays and fitted risk model.
- `extensions/report.json`: response-delay comparisons, refusal and goal changes.
- `sources.json`: experiment source hashes.
- `environment.json`: locally recorded dependencies, core and plugin source hashes.

Raw logs are ignored by Git. The figures and this report are kept with the plugin;
the commands regenerate full evidence. `logs/physical-mission-recovery-20261130/`
and `logs/physical-mission-native-20261130/` retain the earlier pilot runs, including
negative results. `logs/physical-mission-final-20261130/` contains the fresh training
collection and the evaluation before the closed-approach retry fix. That fix was
applied equally to all methods: its improvement to the baselines reduced the
apparent advantage of learning. Earlier evaluations are not substituted for the
final run.

## What the implementation establishes

All three proposed mechanisms have executable implementations: learned continuation
selection, earlier-decision replay labels and explicit contract revision with reply
latency. Physical execution and failure handling are tested. The main research
hypothesis—learned dependencies improving on a strong structural model—remains
unconfirmed. A paper would need more diverse held-out topology and failure families,
sensor uncertainty, stronger baselines and a larger independent evaluation.
