# Majid feedback audit, 29 November 2026

Historical audit. The [1 December follow-up](majid-followup-20261201.md) adds
ordinary Sync mission support. The recording requests executor choice; it does
not explicitly assign dynamic replacement inside ROS workers. That part of this
audit is an inferred integration extension, not a verbatim meeting requirement.

Scope: Iaroslav's main planning plugin, checkout `main-plugin`, branch `main`,
base `dec42eb` plus local changes. This review does not assign other presenters'
campus or Gazebo work to the planning plugin. Nothing was sent or pushed.

## Sources checked

The three 24 November recordings contain video and automatic captions, but no
audio track. Caption crops were sampled across the recordings and the relevant
discussion was read again. Times below are approximate and the wording is a
paraphrase. Captions are imperfect; hidden captions cannot establish an instruction.

| Source | Relevant discussion |
| --- | --- |
| Saved 3 November audio transcript, 00:15–01:32 and 08:51–09:49 | Tasks can select planners/perception; implement reusable behavior stages using HD-map rules, understand OpenDRIVE, provide a profile and test with CARLA |
| Existing 18 November recording review, 00:00–03:22 | Reusable TaskStrategy, separate coordination/planners/detectors, capabilities, SensorFrame, BasicSim checks and community-plugin packaging |
| `Screencast from 11-24-2026 01:43:58 PM.webm`, 00:00–00:55 | Allow ordinary Sync/Async/ROS executor choices; standardize perception results in the PM/core |
| `Screencast from 11-24-2026 01:46:55 PM.webm`, 00:00–00:37 | Follow AVLite code style and keep the API small |
| Same clip, 01:08–02:28 | Majid prefers extensible base/derived types rather than a closed enum of environment object kinds; AVLite also serves non-road domains |
| Same clip, 03:00–05:17 | Environment-marker model, optional shared PM data, planner capabilities; discuss with the team and put shared API work in the backlog |
| Supplied meeting screenshot at meeting timer 29:24 | Suggestion about reusable scenario generation and possible core support; no finalized API is stated |
| `Screencast from 11-24-2026 02:31:40 PM.webm` | Campus/Gazebo presentation and its maintenance/dependency issues; excluded |

The 3 November source used here is the saved machine transcript, not a fresh
listen: the original `.m4a` is unavailable at its former path. The 18 November
entry uses the [earlier recording review](../history/zoom-review-20261124.md).
The original 24 November files remain in the user's Screencasts directory.
Extracted caption sheets are temporary review aids, not repository assets.

The second recording also contains a later presentation with captions hidden
by the shared slides. No additional requirements are inferred from those frames.
Parking, neural selection, model training and paper novelty were later user
requests; they are not silently counted as instructions from these excerpts.

## Requirement to implementation

| Requirement | Implementation and checks | Status |
| --- | --- | --- |
| Select planning/perception strategies using tasks | `execution/coordinator.py`, `execution/switch_task.py`; candidate validation, rollback, stopped handover and stale-data invalidation | Implemented; six repeated drives checked again |
| Separate behavior, path, speed and detection | Public stages and binding interface; task selects registered strategies, independent perception providers publish observations | Implemented; plugin contract and coordinator tests |
| Use standard executors | `01-execution.patch`: executor-owned boundary and startup lifecycle; four profiles through the actual AVLite factory | Sync and stopped/joined Async verified on proposed core; remote ROS replacement remains open |
| Do not tie the perception interface to CARLA | SensorFrame input, named requirements, immutable snapshots with capture time/frame/source and explicit map association | Implemented; independent producer and invalid/stale/future observation tests |
| Make common environment data extensible | `02-environment.patch`: generic marker/snapshot and separate canonical road types; plugin imports shared identities when installed | Implemented locally as a review proposal; team acceptance pending |
| Keep the core API small | Public executor boundary, observation messages and one-method scenario protocol; no planner, detector or simulator SDK added to core | Three reviewable patches against a pinned clean upstream base |
| Reusable scenarios and possible core support | Shared run/replay/suite, BasicSim and controlled CARLA adapters, resolved seeds, independent truth audit, failure search/reduction, reports; `03-scenario.patch` | Implemented locally; ownership/schema decisions pending |
| Community-plugin integration | Registry entry, exports, profiles, installation guide and compatibility CI already present | Existing implementation retained and checked; no new publication this turn |

The scenario suggestion does not establish that every simulator, race/parking
tool or sensor benchmark must be replaced. The shared runner currently handles
controlled road cases. The external-adapter fixture demonstrates the interface;
it is not a third simulator.

## Added during this review

- A small shared `ScenarioBackend.run(emit)` proposal with a non-road contract
  fixture; its simulator/domain schema stays outside core.
- Plugin selection of the canonical scenario protocol, with stock-core fallback
  and an explicit error for a partial core installation.
- CI coverage of the three-patch bundle, four ordinary-executor profiles and
  scenario comparison/replay. Remote CI has not run for these local edits.
- Corrected the Scenario Lab report: its six stock-core skips concern the
  execution API, not the observation API.

## Checks run now

The plugin was copied outside the development-core directory to avoid the demo
loader selecting a sibling `avlite/`. Installed Python dependencies were reused;
this is not a clean installation from an empty environment.

| Check | Result |
| --- | --- |
| Clean upstream base and sequential application of all three patches | Passed; every patch and before/after file hash matches `manifest.json` |
| Core execution and observation suites, including new scenario contract | 90 passed |
| Complete plugin suite with proposed core | 385 passed, no skips |
| Complete plugin suite with stock upstream 0.6.7 | 379 passed, 6 skipped |
| Factory profiles: road/race × ordinary Sync/Async | 4/4 passed; race profiles include two rivals; no CARLA import |
| Repeated BasicSim handovers | 6/6 passed; moving switch rejected, stopped switch succeeded, motion resumed in the same world |
| Shared-runner normal/delayed cases × rules/tree | 4/4 passed |
| Saved-input BasicSim replay | Passed with identical trace hash |
| Ruff lint/format and whitespace check | Passed; 172 Python files formatted |

Both clean core checkouts start at
`1df512a3718d78a4d737e07178a9db03cf5d4f05`. The six stock skips are guarded
ordinary-executor tests in `tests/test_execution_modes.py`; all run against the
proposed core. They are not skipped driving scenarios.

This review did not start a new CARLA session. The earlier same-day physics runs
remain recorded in [Scenario Lab validation](scenario-lab-20261129.md): four
normal passes, two retained deadline failures and two passes with a separately
extended budget. They use scripted observations, not camera recognition. Their
limitations and the retained failures still apply.

Local evidence: `logs/majid-audit-20261129/`, including test logs,
`patch-verification.json`, four factory JSON files, `handovers.json`,
`scenarios/` and `replay/`. Logs are ignored by Git. Reproduction commands and
the exact upstream base are in the [review bundle](../proposals/upstream-review-20261126/README.md)
and `.github/workflows/community.yml`.

The installed `avlite-executer-ROS2` source was also inspected. Its
`p41_ros_launcher.py` does not override `stack_update`; tasks run in the main
process after worker startup. `PlannerNode._on_global_plan` updates a route on
the existing worker planner, not the strategy class. `pm_snapshot_commands.py`
does not carry the proposed environment observations. Source hashes and the
inspection result are in `ros-source-review.json`. No live ROS run was performed,
and the installed plugin was not modified. These are concrete adapter gaps;
the existing route topic cannot substitute for an acknowledged stack replacement.

## Still open

1. Maintainers must decide shared type/capability names, road-message semantics,
   PM ownership and scenario API placement. The patches are ready for review;
   local code cannot constitute their approval.
2. Remote ROS worker replacement is not implemented. It requires worker-side
   construction/publication, acknowledgement and failure handling; replacing a
   local mirror would not replace remote planners. The current boundary refuses
   this unsupported operation. Existing ROS argument checks are not evidence of
   distributed handover.
3. The current observation proposal has one final publisher. Multi-producer
   fusion, hardware clock synchronization and ROS wire encoding are not covered.

These limits prevent an unqualified claim that every executor and integration
request is finished. The [meeting draft](../proposals/majid-follow-up-20261126.md)
asks for the decisions needed to continue, without claiming upstream acceptance.
