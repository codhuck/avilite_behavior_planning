# Time to stop and outcomes at a fork

At the first stopped request, AVLite estimates two outcomes from the same
observation. The driver can stay behind the lead vehicle or request a turn
onto a surveyed detour. A branch forecast requires both the entry scan and
the geometric check. The original policy still controls the vehicle.

## What the estimates mean

- All durations start at the observation. Add the request time to compare
  them with an absolute deadline. The recording ends at 45 s.
- Clearance is the time until the current lane's lead track first reaches
  the end of the conflict zone (22 m in gate coordinates) in a fresh scan.
  The ego vehicle can move during this period.
- Completion means AVLite reports `COMPLETE` on the requested road.
  On-time success also requires the original contact, footprint, tracking,
  speed and clearance checks. A refused turn followed by a successful trip
  along the main road counts as a failed turn.
- At 5, 2, 1 and 0.68 m from the goal the observer predicts two times.
  Rest begins at the first sample of the final continuous interval with
  absolute speed at most 0.02 m/s. Completion includes the confirmation delay.
  The simulator advances every 50 ms.

## Data and uncertainty

The calibration code uses only the fixed main and branch policies. Among 26
development drives, one branch was unavailable at request time. There were
25 usable outcomes and 24 completed terminal approaches. A drive contributes
at most one residual per output and distance gate. Neither policy names nor
scenario parameters such as the lead vehicle's departure time enter inference.

At the fork, the model adds historical residuals to the nominal travel time.
The main-road pool depends on whether the leader is moving. The bypass pool
shares data across leader speeds. The requested preparation time enters the
branch estimate once. Conditional time quantiles omit unfinished drives.
Completion probabilities keep them in the denominator and use Jeffreys
smoothing. With only one moving-leader main-road example, that group's
empirical quantiles coincide. Treat the probabilities as exploratory.

The online trial adds a separate symmetric band around the median. The
radius uses the 80% finite-sample order statistic of the largest absolute
error in each archived stress pair with an observed outcome. This leaves
the initial 16 evaluation drives out of calibration. The new trials use
scripted traffic on the same geometry. The bands carry no coverage guarantee
under changes in traffic, controller, speed or route geometry.

## Reproduction

Use the plugin directory, the AVLite Python environment and a dedicated
CARLA 0.9.16 server on port 2290. Each recorder loads its own world. Set
`ARCHIVE` to the original fixed fork dataset. To generate a fresh reference,
run `python tools/check_traffic_fork.py --output "$ARCHIVE"` first.
An independent simulation run can produce different tracks.

```bash
OUT=$(mktemp -d)
python tools/check_fork_outcomes.py --output "$OUT/new"
python tools/audit_fork_outcomes.py --archive "$ARCHIVE" --new "$OUT/new" --output "$OUT/validation"
python tools/check_fork_shadow.py --validation "$OUT/validation" --output "$OUT/live"
python tools/audit_fork_shadow.py --validation "$OUT/validation" --live "$OUT/live"
python -m pytest --rootdir=.. --import-mode=importlib -q tests/test_fork_outcomes.py
```

The initial audit fits the model and scores the archived stress set and new
pairs. The live audit checks each recorded forecast against a causal replay,
then checks sensor samples, actions and motion with the original fork audit.
The recorded pairs use the same traffic settings in two independent drives.
The sensor frames can differ between the two runs.

## Results on the fork

The initial replay covered 16 new drives in eight pairs. Fourteen finished
within the 45 s recording window. In the two remaining drives a permanent
obstruction blocked the bypass or the lead did not leave. The median forecast
had 1.68 s mean absolute error (MAE) on finished drives. On the nine comparable
finishes, the original and learned estimates had MAE of 1.30 and 1.34 s.
The empirical 10th–90th percentile range contained just 5 of 14 finishes.

The observer then ran during four new pairs. The first pass flagged one
invalid completion. The final speed in the coast detour was 0.203 m/s.
The forecast fixture now checks the latest vehicle pose as well as the
perception snapshot, holds the brake near the goal, and waits for stopped
readings on successive planner polls at least 100 ms apart. The audit also
checks the last three 20 Hz speed samples. The original archived benchmark
remains reproducible with its original controller.

All eight repeats finished within the tested motion limits. Five met their
deadlines. All 40 forecast events matched their causal replays exactly.
The finish band covered 7 of 8 drives and averaged 5.84 s in width. The
clearance band covered all four main-road observations at a width of 6.89 s.
The Brier score for on-time success was 0.209. This small repeat set cannot
establish reliable probability calibration.

| Forecast origin | Target | MAE (s) | Reference MAE (s) |
| --- | --- | ---: | ---: |
| Fork, all 8 | Finish | 1.35 | — |
| Fork, 5 with both estimates | Finish | 1.61 | 1.73 |
| Fork, 4 main roads | Conflict zone clear | 1.74 | — |
| 5 m before goal | Sustained stop | 0.06 | — |
| 5 m before goal | Confirmed finish | 0.16 | 0.87 |
| 0.68 m before goal | Confirmed finish | 0.20 | 0.23 |

The fork reference is the original choice ETA. Near the goal we compare with
the existing travel profile evaluated on the active road. The extra hold
lengthened the confirmation delay. At 5 m the empirical completion interval
covered only two of eight repeats. Retraining the confirmation model on the
new controller needs a separate dataset. The trial measures forecasts only.
It gives no evidence that changing route selection improves mission success.
