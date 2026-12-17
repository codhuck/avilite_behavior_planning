# AVLite Behavior Planning · BasicSim review

The two examples answer different questions. Does the car respect road rules
when a pedestrian crosses its path? Can it switch from following a route to
parking in a free space and come to rest?

Run from the extracted `avlite-behavior-hdmap` directory. The examples use
AVLite 0.6.7 and Python 3.10. They run locally with scripted observations.
No vehicle, ROS setup, CARLA server, GPU or model download is needed.

## Setup

If you already have AVLite 0.6.7, activate its environment and skip the next
block. For a separate environment on Linux, use the same AVLite revision as CI.
Install Git and Python's Tk bindings first.

```bash
python3.10 -m venv ~/.venvs/avlite-review
source ~/.venvs/avlite-review/bin/activate
python -m pip install 'avlite @ git+https://github.com/AV-Lab/avlite.git@1df512a3718d78a4d737e07178a9db03cf5d4f05'
```

From the plugin directory, install the dependencies and run both checks.

```bash
python -m pip install -r requirements.txt
python tools/review.py
```

Each launch creates a new `logs/review-*` directory. Its AVLite profiles
refer to this copy of the plugin. Your usual startup profile is left alone.

## What to inspect

1. **Road behavior.** Open the printed `urban/report.html` link in a browser.
   Step through the two STOP lines, the signal and the pedestrian crossing.
   In `urban/result.json`, check both STOP events and their dwell times.
   Expect zero collisions, red-light entries and entries onto an occupied crossing.
2. **Parking handover.** Open `parking.json` and follow `history` from
   `APPROACH` through `SETTLING`, `SELECT_SPACE` and `PARKING` to `COMPLETE`.
   Check that the car parked in the selected bay without contact.
   The command prints `PASS` only if both checks succeed.

## Watch the handover in AVLite

On a desktop, run the command below. In the AVLite window, check that
**mission-parallel** and **PlanningBasicSim** are selected, then click **Start**.

```bash
python tools/review.py --gui parallel
```

Watch the car follow the approach route, stop, then reverse into the bay.
The live state and active planner are in
`profiles/parking-assets/parallel-status.json` under the new review directory.
The simulator clock can keep running after the car has parked. Click **Stop**
and close the window. Use `--gui forward` or `--gui reverse` for perpendicular
parking. The local XY view works with the plugin's surveyed route planner.

For a separate bus and pedestrian encounter, run
`python tools/check_rule_behavior.py --output logs/rules` with a new output
directory. The first case in `logs/rules/results.json` records the actions
as the car waits behind the bus, pulls out, yields, resumes and returns to its lane.

## Scope

This checks decisions and planner handovers in simulation. The examples use
scripted actors and simulated occupancy. They do not test sensor accuracy,
physical braking distance or vehicle actuation. The review archive contains
the runtime and these examples. The full repository includes the test suite
and research tools. See `LICENSE` for the MIT license.
