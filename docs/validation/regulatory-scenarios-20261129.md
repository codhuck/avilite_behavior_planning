# Regulatory scenarios, 29 November 2026

Local changes in `main-plugin`, branch `main`, based on `dec42eb` and the earlier
uncommitted Scenario Lab work. No commit, push or team message was made.

## Results

| Check | Result |
| --- | --- |
| Full suite with proposed core API | 401 passed |
| Full suite with clean stock core | 395 passed, 6 skipped |
| Two positive scenarios × three seeds × two strategies | 12/12 passed |
| Strict two-second dwell × two strategies | 2/2 failed the independent dwell contract, as intended |
| Strict comfort bounds × two strategies | 2/2 failed comfort limits, as intended |
| Saved-input replay | Passed, exact trace hash matched |
| STOP counterexample reduction | Four runs; two actors reduced to zero, both STOP violations retained |
| Browser report | Event selection, seeking, full dwell text and playback checked in headless Chrome |
| Ruff lint/format and whitespace checks | Passed |

Both isolated cores start at upstream commit
`1df512a3718d78a4d737e07178a9db03cf5d4f05`. The proposed-core checkout includes
the three local [review patches](../proposals/upstream-review-20261126/README.md).
Dependencies were reused from `avlite-carla`; this is not an empty-environment
installation. The six stock skips concern the optional ordinary-executor update
API, not these scenarios. New scenarios run through the stock-compatible AVLite
stack in separate CLI processes.

## What the cases establish

The positive cases combine STOP stations at road s=18 and s=82, a signal at s=30,
a crossing at s=48, a moving pedestrian and a parked van. Pedestrian start time
and speed vary across seeds 0–2. The fault case adds a two-second dropout and a
two-second period of one-second observation delay.

Each positive run completed and recorded two compliant STOP passages. The audit
measured approximately 1.05 seconds of uninterrupted dwell at each sign against
a one-second requirement. No contacts, non-green entries, occupied-crossing
entries, STOP violations or off-road time were reported in this matrix.

The strict dwell case uses the same planner settings but a two-second acceptance
requirement. It finishes the route and still fails both STOP passages. This is
intentional separation of planner configuration and test criteria, not a repaired
two-second policy. The reducer removes the van and pedestrian without changing
the map, sign requirements or failures. Its minimality claim is only with respect
to the supported actor/fault deletions.

The strict comfort case reports peaks of 3.33 m/s² acceleration, 18 m/s²
deceleration and approximately 361.355 m/s³ absolute jerk at dt=0.05 s. Its bounds
are 3, 4 and 10 respectively. The current Stanley emergency-braking override
produces these large peaks. No controller improvement or comfort guarantee is
claimed; the negative result remains visible.

Both planning strategies implement the same traffic rules. These paired cases
check consistency, not superiority or statistical significance.

## Problems found during verification

The first full stock-core test run failed three new integration tests although
standalone runs passed. Earlier unit fixtures loaded this plugin under different
module names and replaced AVLite's process-global strategy registries. On stock
core, their fallback observation classes consequently had different identities;
the mixed test process treated the signal as unknown. Shared core types masked
this contamination in the proposed-core run.

The new full-drive tests now invoke the real CLI in a fresh process and inspect
its result/exit code. They do not weaken type checking or patch registries to pass.
Loading multiple aliases of the same plugin into one application process remains
unsupported. The initial failure log is retained outside `final/`.

The first negative STOP report lost the partial dwell when motion resumed. The
monitor now keeps the longest continuous interval separately from current dwell
and qualification. A regression test verifies that two interrupted 0.6-second
intervals report 0.6 seconds and do not satisfy a one-second hold.

## Evidence and limits

Final artifacts are in `logs/regulatory-scenarios-20261129/final/`:

- `report.html`, `comparison.json`, `metrics.csv`: 16-case comparison, 12 passed
  and four retained criterion failures; zero runtime errors;
- `positive/` and `negative/`: resolved inputs, copied maps/routes, fingerprints,
  complete traces, event times and criteria;
- `replay/`: exact replay verification;
- `minimized/minimization.json` and `minimized/minimal/`: reduction history and
  independently replayable reduced case;
- `stock-core-tests.log`, `proposed-core-tests.log`, `checks.json`;
- `browser-check.json`, `report-preview.png`: UI verification.

The new STOP runs used BasicSim, not CARLA physics. CARLA inherits the shared
monitor, but this extension has not yet been validated in a new live CARLA run.
STOP geometry comes from the map; this is not sensor-based sign recognition.
The adapter still supports one straight constant-width driving lane, with no
junction right-of-way model. All checks are sampled 2D trajectory checks.

Commands and contract semantics are in [Regulatory scenario checks](../regulatory-scenarios.md).
