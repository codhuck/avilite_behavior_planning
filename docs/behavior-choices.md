# Behavior-choice scenarios

These episodes exercise `RuleBehaviorTask` through AVLite's synchronous executor,
route planners and parking controller. They test the action lifecycle before
training a selector. They do not compare learned policies or establish a diffusion
advantage.

## Fixed matrix

| Family | Change | Required behavior |
| --- | --- | --- |
| `bus-0..2` | One to three opposing vehicles; 3–5 m/s traffic | Wait, bypass the parked bus, return to following |
| `crossing-0..2` | Pedestrian starts crossing when ego reaches the approach | Interrupt the bypass, yield, resume, follow |
| `exit-0..2` | One to three vehicles pass a parallel parking bay | Yield, then pull out in the direction of traffic |
| `readiness-0.5`, `readiness-2` | Route planner unavailable for 0.5 or 2 seconds | Brake, acknowledge cancellation at standstill, resume after recovery |
| `observations-0.5`, `observations-2` | Stop publishing observations for 0.5 or 2 seconds | Hold after freshness expires, then resume with current observations |
| `parking-*` | Target bay becomes occupied during approach and clears at 25 seconds | Approach, wait outside the bay, park |

Parking covers forward perpendicular, reverse perpendicular and parallel entry.
Ego reference speeds are 1.5–2.5 m/s on the road fixtures and 1 m/s on the parking
approach. Lane widths are 4.2 and 4.6 m. The wider lane is a fixture parameter,
not a claim that the same path is feasible on every urban road.

The exit case uses a finite same-direction platoon, not an unrestricted traffic
stream. Occupancy changes at the parking bay are scripted appearance/removal;
they test an occupied target, not the other driver's parking maneuver. This
baseline waits for the configured bay. It does not select an alternative bay.

The readiness fault is an injected adapter status, **not a diffusion computation**.
The original latency experiments and their negative results remain separate.

## Run

From the plugin directory, with AVLite and the plugin dependencies installed:

```bash
python tools/check_behavior_choices.py --output /tmp/behavior-choices-basicsim
```

A shorter selection:

```bash
python tools/check_behavior_choices.py \
  --cases bus-1 crossing-1 exit-1 readiness-2 observations-2 parking-parallel \
  --output /tmp/behavior-choices-selected
```

The complete matrix has 16 cases. Unknown or repeated case names are rejected.
Output directories must be new. `manifest.json` records the exact case parameters
and source hashes before execution. Each case writes its own JSON immediately;
`summary.json` records how many requested cases finished. An unfinished batch is
not marked passed. Use `--cases` with a new directory to rerun missing cases.

## CARLA

Use a dedicated idle server, a matching CARLA Python client and the same Python
environment as AVLite. A client/server version mismatch stops the episode.
The runner uses an exclusive lock, rejects existing vehicles and sensors, and
restores the original world on exit. It deliberately creates a flat OpenDRIVE
test surface; these are not Town10 traffic-network or Bench2Drive results.

```bash
python tools/check_behavior_choices.py --backend carla --port 2100 \
  --cases bus-1 crossing-1 exit-1 readiness-2 observations-2 \
          parking-perpendicular_forward parking-perpendicular_reverse parking-parallel \
  --output /tmp/behavior-choices-carla
```

The ego vehicle uses CARLA physics and commands from AVLite. NPCs follow scripted
kinematic motion. Actor geometry is enlarged to include the CARLA mesh envelope
where necessary. Observations use simulator tracks: camera/LiDAR detection is not
part of this experiment. Closing the runner destroys its actors; it does not stop
the server process.

## Criteria and records

Every episode requires physical completion, the expected action sequence, no
body-envelope contacts and no departure from the supplied permitted polygon.
CARLA also records its collision callbacks. The body check sweeps ego and actor
polygons across a 50 ms step. It is conservative and is not a continuous-time
collision proof.

For short faults, recovery can occur during braking. A second bypass may begin
without an intervening WAIT skill, but cancellation must be acknowledged at a
physical standstill and the restart must follow recovery. Occupied-bay episodes
must contain a stopped wait and must not start parking before the bay clears.

Each JSON contains actions, reasons, task history, physical pose, speed, failure
flags and observation timestamps. The scenario script contains future events;
the behavior context receives current actor states and observation timestamps.
No future crossing time or clearance time is supplied to the policy.

Keep unsuccessful runs as well as successful ones. Source hashes distinguish
changed fixtures and corrected checks. Repeated deterministic runs check replay;
they do not count as new independent traffic scenarios.
