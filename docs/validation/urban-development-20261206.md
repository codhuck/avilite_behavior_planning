# Town10 development follow-up

This version adds physical pedal feedback, participant-level collision diagnostics,
background pedestrian guards and persistent-obstruction reporting. It does not
connect diffusion to these scenes or implement a legal lane-changing planner.

Six physical runs: 2 routes completed, 0 full passes, 0 execution errors.

| Scene | Route complete | Time, s | Peak km/h | Peak accel / brake, m/s² |
| --- | --- | ---: | ---: | ---: |
| junction_crossflow | True | 68.9 | 28.6 | 8.02 / 13.03 |
| occluded_crosswalk | False | 90.0 | 28.9 | 8.16 / 12.16 |
| crosswalk_crowd | True | 68.6 | 27.7 | 8.77 / 12.25 |
| signal_and_dropout | False | 90.0 | 25.7 | 8.08 / 12.30 |
| stopped_bus | False | 90.0 | 18.2 | 2.18 / 12.31 |
| queue_spillback | False | 90.0 | 26.8 | 8.01 / 11.85 |

## Changes and evidence

- First gear is selected while held at startup. Pedal feedback replaces acceleration/3 as a throttle mapping. Command bounds are +2 and −4 m/s²; measured response is audited independently.
- Every actor has collision diagnostics. Lost-walker errors retain participant IDs, times and impulses. Cleanup restores traffic and signal settings even when encoding fails.
- Diagnostic run urban-control-dev1 identified traffic_3/walker contacts around 18.8 s. Traces show the walkers walking into a stationary car. Current walkers pause before occupied paths; background traffic also yields to predicted pedestrian conflicts.
- A five-second stationary obstruction with fresh observations emits reroute_required. Dropout resets the timer. This is a mission-layer signal only; it does not authorize a bypass.

## Limits and retained failures

On the junction fixture, the maximum measured launch acceleration in the first
five seconds decreased from 9.99 to 2.14 m/s². Its route completed in 68.9 s
(previous run: 69.4 s). Across the full episode, peaks remain 8.02 m/s²
acceleration and 13.03 m/s² braking. This is a single-run engineering comparison,
not evidence of a general performance improvement.

The signal/dropout run recorded native contacts with vehicle IDs absent from
the fixture name lookup, while the sampled footprint audit counted zero
contacts. Both channels are retained and the run fails. Their disagreement
requires investigation of actor lifecycle and collision geometry; it is not
treated as a false positive or discarded. Two routes completed in this final
matrix, compared with three in the earlier baseline. Changed participant
behavior and unresolved blocking mean overall driving performance has not
been demonstrated to improve.

Acceleration/braking acceptance bounds remain 3 and 4.5 m/s². No limits or measured velocities were relaxed. Gear transitions and low-speed braking still produce excessive peaks.
The occluded crossing now exposes a waiting deadlock instead of silently losing pedestrians. Bus/queue recovery still requires a legal, collision-checked lane-change or alternative mission route.
Background policy changed, so these runs are not an isolated ablation of ego control. Observations come from simulator state; recordings do not drive perception. One seed is an engineering regression test, not statistical evidence of superiority.

The smoother coasting experiment in urban-development-20261206-a overran a STOP target and was rejected. Its logs and videos remain on disk. The final version restores throttle clearing on negative acceleration commands.

## Reproduction and artifacts

Run tools/check_urban_town.py with --backend carla --record --seeds 301 --speeds 10 and the desired --cases. Use a fresh --output directory and an idle dedicated CARLA 0.9.16 Town10HD_Opt server.
The final-b batch received SIGTERM during its second case. Its completed crosswalk_crowd result/video were preserved; the unfinished signal episode is excluded and was rerun in final-c.

Source fingerprint: `bb106e81d8b76307d3a6665c98929e990e78a3c3e86d5c896c7d09d030703e38`. The local source archive was checked against every recorded file hash. 69 tests passed; Ruff and formatting checks passed.

Videos and raw results are indexed locally at ~/avlite/logs/urban-development-summary/README.md. The summary JSON records paths, video hashes, metrics and all failure reasons.
