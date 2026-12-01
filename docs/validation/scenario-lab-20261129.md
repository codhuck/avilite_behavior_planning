# Scenario lab checks, 29 November 2026

Implemented in the plugin's `main` checkout, based on `dec42eb` with local changes.
The AVLite core and neural-agent checkout were not changed for this extension.
Existing core-interface proposals in this working tree remain separate work.

## Recorded runs

| Check | Result |
| --- | --- |
| Full plugin suite with the local core | 383 passed |
| Full plugin suite with isolated stock AVLite 0.6.7 | 377 passed, 6 skipped |
| Stock-core BasicSim comparison: normal and delayed cases, both strategies | 4/4 passed |
| CARLA saved-input replay | Passed; trace hash also matched in this run |
| Scenario and Scenario Lab tests | 36 passed |
| CARLA normal scenario: seeds 0 and 1, rules and tree | 4/4 passed |
| CARLA delayed observations: 65-second deadline, seed 0, both strategies | 2/2 failed completion deadline |
| CARLA recovery: separate 80-second budget, seed 0, both strategies | 2/2 passed, completed at 66.85 s |
| BasicSim seeded search | Seed 0 passed; seed 1 failed completion and waiting limits in both strategies |
| BasicSim reduction | 7 runs; 3 actors and 1 fault reduced to 1 actor and no faults |
| Offline report | Rendered in headless Chrome; selection, seek and play/pause checked |
| Style | Ruff checks and formatting passed |

Stock compatibility used an isolated plugin copy and a clean checkout of
AVLite `1df512a3718d78a4d737e07178a9db03cf5d4f05`, reusing installed dependencies.
The six skips concern the proposed ordinary-executor stack-update API, absent
upstream (`tests/test_execution_modes.py`), not the observation contract.
This is not a clean dependency installation. Live CARLA used the local development
core; no CARLA-on-stock-core claim is made.

Live physics runs used a matching CARLA 0.9.16 client/server and an RTX 4060.
The four normal runs completed at 58.25 s (seed 0) and 64.15 s (seed 1).
The independent sampled footprint audit reported zero contacts, non-green
entries, occupied-crossing entries and off-road time in all eight matrix runs.
The 65-second cases were still moving near the endpoint when time expired.
They remain failed results; increasing the budget is a separate recovery check,
not a repair of the original deadline. The recovery trace includes an observation
staleness stop, a dropout stop, and resumption after fresh observations return.

Both strategy configurations implement the same traffic rules. Equal results
are a consistency check, not evidence of improvement over an independent planner.
There is no statistical performance claim from these small samples.

## Failures retained

The first CARLA adapter run stalled after reporting future-dated observations.
History lookup had allowed a small epsilon past the requested capture time;
strict freshness validation correctly rejected those frames. Lookup now selects
only timestamps at or before the request. A regression test covers the floating
point boundary. The original failed trace remains in `carla-first/`.

Heading interpolation in the audit now takes the shortest rotation across ±π.
The previous interpolation could rotate a footprint through an obstacle even
when the two recorded headings described nearly the same orientation.

The search fixture deliberately includes stationary pedestrians. Seed 1 leaves
one on the crossing, so waiting is safe but the mission cannot satisfy its
completion/waiting contract. Reduction preserves both failures while removing
two unrelated actors and the observation dropout. It completed a one-deletion
pass within its budget; this is not a globally minimal scene and is not evidence
that the planner should drive through the pedestrian.

Large finite-difference acceleration/jerk peaks are reported rather than hidden.
They are diagnostics from the CARLA/control integration, not passed comfort
criteria. Longitudinal recovery and comfort tuning remain future work.

## Scope and artifacts

The new CARLA adapter drives the ego through AVLite on a generated straight road.
NPC movement and traffic-signal observations are scripted. It does not evaluate
camera/LiDAR recognition, junction navigation, racing or parking. Those existing
plugin tools have not been replaced by this controlled-road adapter.

Evidence is under `logs/scenario-lab-20261129/` in this checkout:

- `report.html`: combined 12-case dashboard (8 passed, 4 expected/retained failures);
- `carla-suite/report.html`: four normal physics runs;
- `carla-faults/report.html`: strict deadline failures;
- `carla-recovery/report.html`: eventual recovery with the separate time budget;
- `search/report.html`: parameter search and paired comparisons;
- `minimized/minimization.json`: removal attempts and retained failure types;
- `minimized/minimal/report.html`: the reduced failure trace.

The logs contain copied assets, resolved inputs, source/dependency fingerprints,
full traces and JSON/CSV metrics. They are ignored by Git; reproducible inputs,
runner, evaluator and tests are part of the source. Browser previews sample at
most 351 frames; acceptance evaluates every frame.

Commands and limitations are in [Scenario Lab](../scenario-lab.md).
After the last live run, no vehicle/walker/sensor/controller actors remained,
and the server was asynchronous again. The container started for this session
was stopped to release GPU memory. Cleanup evidence is in `server-cleanup.json`.

No remote CI or publication was performed for this local update.
