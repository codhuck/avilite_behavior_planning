# Planning-plugin follow-up, 1 December 2026

Local changes in `main-plugin`, branch `main`. Nothing was pushed or sent.

## Scope from the meeting

Majid asked to preserve the choice of AVLite executors, keep interfaces small,
use extensible perception data and consider reusable scenario support. He did
not explicitly request dynamic planner replacement inside ROS processes. The
[29 November audit](majid-audit-20261129.md) maps the visible captions to code;
its ROS item was an inferred integration extension.

## Changes

Parking and mission holds no longer require the custom executor on the proposed
core. Ordinary `SyncExecuter` now provides ordered task callbacks before a tick,
before replanning, when applying a command, and before reset. The mission receives
the same sensor frame as planning. Command filtering remains active when tasks
or paced control updates are disabled. Exceptions discard the old command.

`MotionHoldTask` implements vehicle braking in the plugin. The core callback API
contains no parking decisions or vehicle command types. Task requirements are
checked during stack assembly; executors lacking the phases fail before worker
startup. `PlanningSyncExecuter` supplies compatibility hooks on stock AVLite and
avoids duplicate callbacks when the core already implements them.

Parking stack publication now uses the executor-owned update boundary. Profile
generation accepts `--executor SyncExecuter`; diagnostics check whether the
installed core supports the required lifecycle. The default remains the stock
compatibility adapter. Parking, adaptive and recovery tasks use the same motion
hold helpers.

Added `04-task-lifecycle.patch` to the review bundle. All four patches and their
before/after file hashes were verified by applying them sequentially to a fresh
copy of upstream `1df512a3718d78a4d737e07178a9db03cf5d4f05`.

## Final checks

| Check | Result |
| --- | --- |
| Complete plugin suite on isolated proposed core | 495 passed, no skips |
| Proposed-core execution/environment/scenario tests | 97 passed |
| Stock 0.6.7 mission, LiDAR, adaptive/recovery and diagnostic regression tests | 141 passed, 41 skipped |
| Ordinary Sync profiles: forward, reverse and parallel parking | 3/3 completed through the normal AVLite factory; zero footprint contacts |
| Patch and source hash verification | All four patches passed |
| Plugin Ruff lint and formatting; Git whitespace checks | Passed |

The stock skips are parametrized ordinary-Sync mission checks that require the
new lifecycle API. The compatibility-adapter cases run on stock core. They are
not failed runs being relabelled as successes. Dependencies were reused from the
local Python environment; this was not a clean operating-system installation.
The plugin copy was outside the development AVLite tree to prevent its loader
from silently selecting that tree. Factory reports record the actual core path.

The parking runs reached COMPLETE at 40.25 simulation seconds (forward), 40.05
(reverse) and 33.05 (parallel). They used BasicSim, surveyed bays and scripted
parked vehicles. Sensor-contract tests use calibrated synthetic LiDAR frames.
There was no new CARLA session, real-camera benchmark or real-vehicle run.

Tests cover disabled tasks, invalid mission inputs, old control commands, reset
restoration, stale/missing LiDAR, occupancy rejection and physical completion.
The generic lifecycle tests also use differential-drive commands, so the core
interface is not coupled to Ackermann braking.

Local logs and factory JSON: `logs/majid-followup-20261201/` (ignored by Git).
Reproduction and CI commands are in [missions](../missions.md),
[executor compatibility](../executor-compatibility.md) and the
[core review bundle](../proposals/upstream-review-20261126/README.md).

## Remaining decisions and limits

- Shared perception fields/capability names and the placement of the small
  scenario interface still need maintainer agreement. The patches are proposals,
  not accepted upstream changes.
- Ordinary Async supports stopped-and-joined planner selection. Continuous
  parking/mission callbacks are not implemented for Async or ROS. Distributed
  ROS replacement is a possible next scope, not an explicit unfulfilled demand
  from the available meeting excerpt.
- The shared scenario runner covers controlled road cases. Race/parking and
  sensor-recognition experiments retain their separate tools. Multi-producer
  fusion, hardware-clock synchronization and ROS observation transport are not
  included in the common observation proposal.

The [updated meeting draft](../proposals/majid-follow-up-20261126.md) asks for
interface decisions and states these limits. It has not been sent.
