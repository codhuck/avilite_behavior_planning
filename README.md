# AVLite Behavior Planning

An [AVLite community plugin](https://github.com/AV-Lab/avlite-community-plugins)
for road driving, parking and racing. The behavior tree decides when to wait,
yield, pass or continue. The active planner produces a path and a speed profile
for the controller. A mission can switch planners during a trip.

For example, the car follows a surveyed route to a parking area, stops, checks
which spaces are free and hands control to the parking planner. The car stays
stopped if the planner cannot find a valid entry path.

## Try it in AVLite

Use Python 3.10 and AVLite 0.6.7. For a clean environment, follow
the [setup instructions](docs/review.md). If you have the review ZIP, open
the extracted `avlite-behavior-hdmap` directory. To get the review branch
from GitHub instead, run

```bash
git clone --branch research/diffusion-planning --single-branch \
  https://github.com/codhuck/avilite_behavior_planning.git avlite-behavior-hdmap
cd avlite-behavior-hdmap
```

From the plugin directory, run

```bash
python -m pip install -r requirements.txt
python tools/review.py
```

The command runs two checks in BasicSim. It prints the path to a new
`logs/review-*` directory and exits with a nonzero code if a check fails.

| Check | What to look for | Output |
| --- | --- | --- |
| Urban route | Two complete stops, a traffic light and a pedestrian crossing | Open `urban/report.html` in a browser |
| Parallel parking | Approach, standstill, bay selection and parking | Inspect `history` in `parking.json` |

To watch the parking handover in the AVLite visualizer, run

```bash
python tools/review.py --gui parallel
```

Check that **mission-parallel** and **PlanningBasicSim** are selected, then
click **Start**. The **Parking mission** panel shows when
`ReferencePathPlanner` hands over to `ParkingPlanner` and the speed at that
instant. The launcher uses a separate profile directory for each run.
The [review guide](docs/review.md) describes the expected results, two other
parking modes and a bus bypass interrupted by a pedestrian.

These examples use scripted observations. They require no vehicle connection,
CARLA, ROS or external model weights. They check planning decisions in simulation.
They cannot establish braking performance or sensor accuracy on a RoboEV.

## Use the plugin in your own stack

The registry name is `avlite-behavior-hdmap`. AVLite loads the plugin from
its directory. The pip install above installs dependencies and the separate
perception package.

The [catalog profile](avlite-behavior-hdmap.yaml) starts on Yas Marina.
Use `python tools/review.py --gui race` for two scripted rivals.
The `--gui road` profile is a short lane-following example. For the crossing
and traffic light, use the urban replay above.

| Task | Guide |
| --- | --- |
| Choose a planner or request a handover | [Task coordination](docs/task-coordination.md) |
| Change the road rules or inspect the tree | [Behavior tree](docs/behavior-tree.md) |
| Specify parking spaces and approach routes | [Parking missions](docs/missions.md) |
| Add camera or LiDAR observations | [Perception](docs/perception/sensors.md) |
| Write and replay a scenario | [Scenario format](docs/scenarios.md) |
| Compare scripted observations with LiDAR and camera input | [CARLA traffic checks](docs/validation/traffic-sensors-20261218.md) |
| Build a review ZIP or configure an existing installation | [AVLite integration](docs/community-plugin.md) |

## Development

From the full checkout with `pytest` and `ruff` installed, run

```bash
python tools/check_repository.py
ruff check .
ruff format --check .
python -m pytest --rootdir=.. --import-mode=importlib --tb=short -q tests
```

See [architecture](docs/architecture.md), [public API](docs/api.md),
[testing](docs/testing.md) and [contributing](CONTRIBUTING.md).
The [documentation index](docs/README.md) separates the supported examples
from research on mission recovery, diffusion and planner selection.

[Changelog](CHANGELOG.md) · [MIT license](LICENSE)
