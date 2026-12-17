# Motion/computation experiment — 5 December 2026

This is a functional pilot on the local development core. It is not evidence of
statistical superiority, a novel learned policy, or real-road readiness.

## Protocol

The run uses AVLite's `PlanningSyncExecuter`, `PlanningBasicSim`, the existing
parking solver and `ParkingController`. A real subprocess computes from a future
initiation pose. Physics advances at one simulation second per wall second
while work is outstanding. Once computation is finished, integration can run
faster. Occupancy is explicitly simulated geometry; no CARLA sensor claims.

Calibration used three end-to-end process/search measurements per effort. Each
policy received a fresh copy. The ordinary series contains four cases, five
policies and two repetitions (40 runs). The stress series contains three cases
and five policies (15 runs), with a separately declared 3 s delay after each real
search. Calibration was not given the injected future delay.

All **55/55** runs completed parking. The independent per-tick footprint checks
recorded **zero collisions and zero drivable-boundary violations**. This includes
the baseline methods, which have the same recovery and safety guards.

## Measured outcome

Means below are descriptive across a small set of deterministic fixtures. They
are not confidence intervals and do not establish generalization.

| Policy | Ordinary mission time, sim s | Delayed mission time, sim s | Delayed stationary compute wait, sim s |
| --- | ---: | ---: | ---: |
| `early` | 28.58 | 30.10 | 1.58 |
| `stop` | 28.96 | 34.37 | 4.88 |
| `slow` | 28.59 | 33.03 | 1.18 |
| `compute_only` | 28.63 | 29.98 | 1.45 |
| `joint` | 28.67 | 32.58 | 1.18 |

The joint scheduler is not the best method on these fixtures. In the delayed open
and changed-obstacle cases its conditional-tail fallback slows the car too much.
For the coarse-failure geometry, choosing another site can hide the calculation
behind a longer approach; the computation-only baseline also benefits from this.
The experiment therefore does **not** isolate an advantage of joint selection.

The model is estimating process startup plus search/transport/poll time. These
small geometric searches are fast; an injected wait must not be reported as
complex solver computation. A stronger study needs real workload variation and
runtime calibration on independent geometry and machines.

## Audit files

Local raw artifacts are retained in:

```text
logs/compute-motion-20261205/final-normal/
logs/compute-motion-20261205/final-delay/
```

Each directory contains calibration, per-tick poses/speeds and compute-pending
flags, worker/handover events, runtime samples, source hashes and a summary. The
logs are excluded from the release archive by the existing repository policy.
The two series have identical implementation source hashes. No tick overruns
were recorded in these series. The source hashes, rather than the containing
Git commit, identify this uncommitted local run.

Reproduce from the plugin root in an AVLite environment:

```bash
python tools/check_compute_motion.py --output logs/compute-repeat --repeats 2
python tools/check_compute_motion.py --output logs/compute-delay-repeat \
  --injected-delay 3 --cases open coarse_failure changed_obstacle
```

The [method guide](../compute-motion.md) specifies the APIs, cost function,
clock assumptions and limitations. Passing these fixtures does not validate
ROS/threaded operation, arbitrary road geometry, moving handovers, uncertain
perception, or CARLA.

## Software checks

On the same local development checkout, the complete standalone suite passed:
**513 passed in 106.90 s**, with no skipped tests. This includes 14 new tests
for runtime estimation, scheduler limits, asynchronous ownership, observation
freshness, wrong-world responses, changed obstacles and physical handover.

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest --rootdir=.. \
  --import-mode=importlib -q tests
ruff check .
ruff format --check .
python tools/check_repository.py
```

The style checks passed and the repository checker verified 254 local links.
The suite was run against the local development AVLite core; this run alone
does not establish compatibility with the pinned upstream release.
