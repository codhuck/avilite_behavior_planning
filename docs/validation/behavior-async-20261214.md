# Background preparation at a surveyed fork

A vehicle following a queue can either stay on its route or enter an independent
detour. This experiment measures how much of the turn preparation can finish
before the stopped vehicle needs the route. The original timer experiment
remains available in `tools/check_fork_preparation.py`.

## What runs in parallel

The control thread copies the surveyed centreline, road polygon, vehicle
dimensions, clearance and speed cap. A single worker checks the geometric
speed limit for cancelling the manoeuvre along the route. If the cap is
admissible, it builds the AVLite global plan with a terminal speed envelope.
The survey is known before the drive. No traffic predictions, actor handles,
simulator calls or live permissions go into the job.

The control thread polls without waiting. It reconsiders the fork at each tick
and may choose the main road even after requesting the detour. A pending
request can keep the vehicle yielding for at most one simulation second
before the current attempt is abandoned. This watchdog cannot make a plan
ready. A plan is consumed once. Changes to the copied inputs invalidate it.
Both the stopped state and live entry checks must pass before installation,
including six consecutive clear scans, lane separation, a current sensor
frame and the usual AVLite route check. The check continues to use live
actors. The worker is joined only when the trial is torn down.

## Comparison

Each traffic script runs once per mode. The order rotates between scripts.
The three arms share the same build, admission logic, forecast model and
controller. All configured preparation delays are zero.

| Mode | Build trigger | Where the build runs |
| --- | --- | --- |
| inline | Stopped request | Control thread |
| requested | Stopped request | Worker |
| early | Three clear scans and an eligible lead track, or the request itself | Worker |

The seven scripts cover lead departure, a queue, a moving leader, a closed
entrance, a LiDAR outage, a later obstacle and an entrance closure just after
the first request. An early job may be wasted. In particular, a change of
road between arms makes a travel-time comparison ambiguous. Use the
`same_branch` field in `comparison.json` for matched turn comparisons.

## Running the experiment

Start a dedicated CARLA 0.9.16 server on port 2290 with camera rendering.
Use the plugin directory in the AVLite environment. Set `VALIDATION` to
the directory containing `model.json` and `stress.json` from the
[fork forecast experiment](behavior-outcomes-20261214.md).
The observer logs estimates and has no authority over motion.

```bash
OUT=$(mktemp -d)
python tools/check_async_fork.py --validation "$VALIDATION" --output "$OUT"
python tools/audit_async_fork.py --validation "$VALIDATION" --output "$OUT"
python -m pytest --rootdir=.. --import-mode=importlib -q tests/test_async_fork.py
```

The recorder resumes completed drives if the source hashes, model and
case definitions match. The audit checks the manifest, trigger sequence,
worker identity, clock order, decisions, motion envelope, terminal stop
and selected camera and LiDAR frames. A partial matrix fails the audit.

## Reading the measurements

The recorder uses the monotonic host clock for durations in milliseconds
and the worker CPU clock for CPU time. CARLA advances in 50 ms steps.
Simulation seconds and host seconds can differ considerably.

- `build_ms` measures work inside the builder. `queue_ms` includes worker
  startup. `poll_ms` measures how long a finished result waited to be observed.
- `remaining_ms` is the time from the first request until the build finished,
  clipped at zero for a ready plan. `observed_wait_ms` also includes polling.
- `decision_ms` measures the selector at the request tick only. For a delayed
  selection, `selector_peak_ms` includes the later admission tick when
  finding the longest synchronous selector call. `selector_total_ms`
  sums synchronous selector time from submission through selection.
- `selection_delay_s` is the simulation time between request and selection.
  A deferred selection can choose a different road.
- `check_ms` measures final admission including the snapshot comparison.
  `request_tick_ms` covers the full AVLite tick, including the simulator call.

## Measured results

All 21 drives finished within the audited motion limits. Five of the seven
scripts used the detour in all three arms. For those five scripts, the table
uses the median of each per-drive measurement. The last column includes all
seven scripts per arm with a 24 s deadline.

| Build mode | Peak selector call | Total selector time | Deferred turns | On time |
| --- | ---: | ---: | ---: | ---: |
| Inline | 31.61 ms | 31.61 ms | 0/5 | 2/7 |
| Worker on request | 12.52 ms | 13.63 ms | 5/5 | 1/7 |
| Early worker | 13.30 ms | 14.16 ms | 0/5 | 2/7 |

The early worker finished before the request in all five turns. One extra
build went unused when a moving leader cleared the route. The worker itself
took a median of 31.77 ms over six builds compared with 17.74 ms for the five
inline builds. The gain comes from overlapping work with driving. The full
request tick took a median of 32.35 ms with early preparation and 50.51 ms
inline. Individual scripts traded wins and losses. One trial per condition
cannot establish a mission-level advantage.

In the entrance closure script the first occupied scan arrived at 2.40 s,
after selection. Two separate follow-ups moved the obstruction onset to
2.25 s and 2.20 s. Occupied scans arrived at 2.35 s (between request and
selection) and 2.30 s (at initial selection). Both runs retained the original
road, finished at 27.05 s and missed the deadline. These follow-ups are
excluded from the timing table.
