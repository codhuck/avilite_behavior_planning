# Detour completion without a mission deadline

The [earlier detour study](behavior-lead-link-20261213.md) ended each recording
after 45 s. The obstruction in those scripts disappears at 60 s. A recording
that ends while a car is waiting cannot tell us if it will move when the road
reopens.

## Running the comparison

Start a dedicated CARLA 0.9.16 server with camera rendering enabled. The runner
loads a test world and advances it at 20 Hz. From the plugin root in the
AVLite environment, run

```bash
python tools/check_lead_link.py --port 2290 --output /tmp/avlite-progress
python tools/audit_lead_link.py /tmp/avlite-progress
python -m pytest --rootdir=.. --import-mode=importlib -q tests/test_mission_progress.py
```

Use `--case late-linked --case late-original` to start with the connector.
Repeat the command without the case filters to resume the full matrix.
The audit requires all 16 recordings and a matching manifest.

- The default mission has no target time. Both `deadline` and `on_time` are
  null in JSON and blank in CSV. AVLite can prefer a confirmed detour when
  the lead is stopped or the estimated saving exceeds 0.25 s. The inside
  bend shortcut triggered by a schedule is disabled for untimed drives.
- For a time-sensitive mission, pass `--deadline 24` to the recorder and
  use a separate output directory. An on-schedule main route is preferred.
  A missed target does not terminate the drive or override an interlock.
- The 120 s limit is a recording budget of 2,400 ticks. Finishing requires
  stopping at the original goal within the existing 0.8 m tolerance and
  0.02 m/s speed threshold. Physical checks retain the 3 m/s speed cap,
  1 m traffic gap, 0.5 m road clearance and 0.5 m tracking error limit.
  A hold at the recording limit is counted separately from a finish.
- These defaults apply to the [lead comparison](../../tools/check_lead_link.py).
  Older benchmark runners still specify their own timing protocols.

## Reading the results

The [monitor](../../planning/mission_progress.py) consumes post-control
observations. It issues no commands. Each warning needs 40 consecutive ticks
of the same evidence while the car is stopped on the detour. A gap between
frames resets the count. Neither warning stops the recording.

| Field | Interpretation |
|---|---|
| `brake_delay_s` | Time from the first occupied branch scan to a braking command of at least 3 m/s² through the interlock. Zero means the same tick. |
| `longest_stop_s` | Longest continuous stop before completion, including the approach. |
| `both_blocked_s` | Stopped time with obstacles on both the active detour and the candidate exit. |
| `lost_lead_s` | First warning that only absent track IDs veto a measured clear exit with adequate lane margin. |
| `no_motion_s` | First warning that the car remains stationary with a clear route and positive acceleration requests in follow mode. |
| `restart_delay_s` | From the first confirmed clear scan in the final uninterrupted sequence to following above 0.1 m/s after stopping. |
| `held_while_blocked` | In the two closure controls only, verify yielding at rest without changing roads or drifting more than 0.1 m after the 2 s stopping interval. This score uses the scripted times only after replay. |
| `route_changes` | Number of accepted returns after taking the detour. |
| `finish_by_45` | Whether this drive would have finished within the old observation window. |

A lost-track warning can explain a long wait even if the car later drives
away. It cannot prove the exit was safe. The [audit](../../tools/audit_lead_link.py)
replays observations, admission decisions, actor associations and motion.
It compares the two policies only on matching cases. A time difference is
reported only for two valid finishes. One case repeats the same setup.
The closed control keeps both approaches occupied throughout the recording.

## Results on the closed pad

All 16 recordings met the physical limits. At 45 s the policy with track
association had finished 5 of 8 drives and the original policy 2 of 8.
At 120 s **both had finished 7 of 8**. Both held position for the closed
control. Neither showed sustained standstill under positive acceleration.

| Condition | Original finish (s) | With association (s) |
|---|---:|---:|
| Three-second outage | 80.45 | 43.70 |
| Repeat | 80.70 | 43.70 |
| Mirror | 80.45 | 43.70 |
| Late obstruction with connector | 77.45 | 47.45 |
| One-second outage | 41.70 | 41.70 |
| Both roads occupied until 60 s | 80.45 | 80.70 |
| Both roads occupied throughout | Waiting | Waiting |
| Continuous LiDAR | 41.20 | 41.45 |

In the first four pairs, the original policy waited for the obstacle to
disappear. The linked policy rejoined the main road and saved 30–37 s.
The median saving across seven paired finishes was 30 s. In two controls
the linked car finished 0.25 s later. The sample includes one exact repeat
on a single scripted layout. The two observation windows come from the
same recordings. This comparison does not isolate the effect of removing
the scheduling target.
