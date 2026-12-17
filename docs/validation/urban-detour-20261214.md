# Town10 junction and detour tests

The [previous run](behavior-town10-20261214.md) finished two of twelve
episodes. None passed all criteria. This follow-up repeats the six fixtures
in each of two Traffic Manager modes. The seed is 417, the requested cruise
speed is 10 m/s, and the step is 100 ms. Town10HD_Opt runs in CARLA 0.9.16
with the native AVLite road-rules stack and simulator-state observations.

## Reproduction

From the plugin directory, with a dedicated server listening on port 2290,
run each of the three commands independently. Use fresh output directories.
The first two commands return 1 if any episode fails, even when the batch
finished and all result files were written.

```bash
python tools/check_urban_town.py --backend carla --port 2290 --seeds 417 --speeds 10 \
  --cases occluded_crosswalk signal_and_dropout crosswalk_crowd stopped_bus queue_spillback junction_crossflow \
  --free-traffic --output ../logs/free5

python tools/check_urban_town.py --backend carla --port 2290 --seeds 417 --speeds 10 \
  --cases occluded_crosswalk junction_crossflow stopped_bus queue_spillback crosswalk_crowd signal_and_dropout \
  --output ../logs/routed5

python tools/check_urban_town.py --backend carla --port 2290 --seeds 417 --speeds 10 \
  --cases stopped_bus queue_spillback --clear-branch --output ../logs/positive5
```

## Interpretation

The two extra runs are positive controls. In the original scenes, the leading
stationary vehicle physically overlaps the shared approach to both turns.
Moving it forward by 10 m alone still allowed a junction jam in a pilot.
The positive controls also change traffic spawn positions and extend the
budget to 180 s. They check that a real route handover can reach the same
destination when the exit is usable. Report their results separately.

The walker policy changed as well as ego control. This is a regression check
for the combined simulation, with one seed used during development. It
cannot isolate each component's contribution or estimate generalization.
The sensor dropout is scripted. Neither camera perception, a learned
behavior selector nor a physical vehicle was tested here.

## Observed outcomes

| Case | Assigned traffic routes | Free traffic | Clear branch (separate) |
|---|---|---|---|
| `crosswalk_crowd` | Pass, 70.3 s | Pass, 69.8 s | — |
| `junction_crossflow` | Pass, 68.1 s | Pass, 68.1 s | — |
| `occluded_crosswalk` | Pass, 75.0 s | Pass, 88.4 s | — |
| `queue_spillback` | Blocked, timeout | Blocked, timeout | Pass, 100.2 s |
| `signal_and_dropout` | Pass, 73.2 s | Pass, 73.3 s | — |
| `stopped_bus` | Blocked, timeout | Blocked, timeout | Pass, 101.4 s |

In a development run, a traffic vehicle hit the stopped ego in the turn at 23.2 s. The updated system holds the vehicle at the shared STOP when another waiting vehicle and a busy crossing leave a potential conflict. It releases only after an explicit clear crossing observation. The hold is recorded in the trace.
