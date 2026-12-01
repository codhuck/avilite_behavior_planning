# avlite-behavior-hdmap

Road and race behavior planning for [AVLite](https://github.com/AV-Lab/avlite).
Registers planning strategies for STOP signs, traffic lights, crosswalks,
following and overtaking, plus a task that selects and switches between them.
Includes forward, reverse and parallel parking.

**Plugin name:** `avlite-behavior-hdmap`

## Install

Requires Python 3.10+ and AVLite 0.6.7. The plugin is listed in the
[community catalog](https://github.com/AV-Lab/avlite-community-plugins).
To install from source, activate the AVLite environment, then clone and install:

```bash
git clone https://github.com/codhuck/avilite_behavior_planning.git avlite-behavior-hdmap
cd avlite-behavior-hdmap
python -m pip install -r requirements.txt
```

Generate a BasicSim profile and start AVLite:

```bash
python tools/prepare_coordinator_profile.py --mode race \
  --output ~/.config/avlite/community-race.yaml
python -m avlite
```

Select **community-race**, click **Reload Stack**, then **Start**. The example
uses Yas Marina and two scripted rivals. Use `--mode road` with a different
output filename for the small road example. CARLA is not required for either.
The generator registers the plugin path and refuses to overwrite an existing
profile. If you use `AVLITE_CONFIG_DIR`, write the profile there instead.

## Configuration

The [recommended profile](avlite-behavior-hdmap.yaml) uses AVLite's bundled Yas
Marina map and limits reference speed to 3 m/s. The following excerpt shows the
plugin registration and execution adapters:

```yaml
c69_apps:
  c62_community_plugins:
    avlite-behavior-hdmap: avlite-behavior-hdmap
c40_execution:
  c40_bridge: PlanningBasicSim
  c40_executer_type: PlanningSyncExecuter
  c40_local_planner: BehaviorPlanningPipeline
  c40_controller: BehaviorStanleyController
  c40_execution_tasks: [PlanningCoordinatorTask, RaceTrafficTask]
plugins:
  avlite_behavior_hdmap:
    coordinator_initial_strategy: race
    cruise_speed_limit: 3.0
```

The name sentinel resolves under AVLite's managed plugin directory. For another
checkout location, use its path or generate a profile as shown above.

`coordinator_initial_strategy` selects the planning configuration:

| Value | Behavior |
| --- | --- |
| `auto` | `road-tree` on an HD map; `race` on a race map |
| `road-rules` | Road rules implemented as a state machine |
| `road-tree` | The same road rules composed as a reactive behavior tree |
| `race` | Following, passing and returning to the reference path |

Change startup settings with execution stopped, then reload the stack. Mission
tasks can also request a stopped handover through `PlanningCoordinatorTask`.
See [task coordination](docs/task-coordination.md) for the API and
[executor compatibility](docs/executor-compatibility.md) for ordinary sync and
paused threaded execution on the local development core.
Parking missions also support ordinary Sync with the proposed task lifecycle
patch; stock AVLite 0.6.7 continues to use the compatibility adapter.

Sensor results use an optional [environment observation contract](docs/environment-observations.md).
Road planners check for signal/crossing capabilities; generic object detection
alone is insufficient. The shared-core interface remains a proposal.

## Scenario tests

Run a reproducible road case through the AVLite stack:

```bash
python tools/run_scenarios.py run data/scenarios/light-and-crossing.yaml \
  --seed 0 --output logs/scenario-one
```

The report includes physical checks, saved inputs and a replay command. Seeded
variants and comparisons are described in [scenario tests](docs/scenarios.md).
The [scenario lab](docs/scenario-lab.md) adds CARLA physics runs, failure search,
scene reduction and offline HTML trace playback with paired comparisons.
These BasicSim cases use explicitly scripted observations, not camera inference.

[Adaptive missions](docs/adaptive-missions.md) add deadline-aware task selection
from observed failures, with shared probability estimates and optional diagnostic
actions. The guide separates the task-level learning experiment from physical
BasicSim parking tests and describes how to connect execution skills.

[Physical mission recovery](docs/physical-missions.md) adds matched driving
replays for training, complete drop-off-and-parking decisions, earlier-decision
analysis and explicit passenger proposals. It includes comparisons on held-out
surveyed layouts; the guide states the limits of this BasicSim experiment.

## Sensors and parking

For camera/LiDAR perception, run `python install.py` to install and check the
model assets. `python install.py --check` verifies an existing installation.
The CARLA demo requires a matching server, Python API and bridge. Setup and
classifier options are in [classifier setup](docs/perception/classifier.md).

Parking uses `ParkingTask`, `ParkingPlanner` and `ParkingController`. Select the
type through the task API; [parking.md](docs/parking.md) describes the scene
format and examples. The custom **Parking…** dialog requires the development
GUI and is not included in stock AVLite.

For an automatic drive-to-parking handover, use `ParkingMissionTask`. It selects
a confirmed free surveyed space, checks the parking path and holds the brake
after completion or a timeout. [Mission examples](docs/missions.md) include
three parking types and a separate decision-status window. These examples run
in BasicSim with simulated occupancy. Missions can also select spaces from
fresh LiDAR ground coverage; unknown cells block the bay and its approach path.
See the mission guide for calibration requirements and validation limits.
Run `python tools/diagnose_mission.py --profile /path/to/mission-profile.yaml`
to check a complete mission profile before starting the simulator.

## Tests

From this directory, with `pytest` and `ruff` installed:

```bash
python -m pytest --rootdir=.. --import-mode=importlib -q tests
ruff check .
ruff format --check .
python tools/check_repository.py
python tools/coordinator_demo.py --mode both --repeat 3 --output logs/coordinator-check.json
```

See [testing](docs/testing.md) for profile checks, parking scenarios and recorded
results. The BasicSim examples use simulated observations. The camera model is
CARLA-adapted; real-road operation and arbitrary race traffic remain unvalidated.

## Repository layout

| Directory | Contents |
| --- | --- |
| `planning/` | Road and race planners, behavior tree and dispatcher |
| `parking/` | Parking planner/controller, search, occupancy and visibility |
| `perception/` | Regulatory geometry, observations and sensor detector |
| `execution/` | Coordination tasks, handovers and runtime adapters |
| `missions/` | Experimental completion models, recovery policies and contracts |
| `scenarios/` | Scenario schemas, backends, replay and evaluation |
| `avlite_signal_perception/` | Separately installable traffic-light classifier |
| `profiles/`, `data/` | Example settings, routes and map fixtures |
| `models/`, `experiments/` | Model metadata and recorded experiment summaries |
| `tests/`, `tools/` | Tests, scenario runners and offline analysis |
| `docs/` | Setup guides, API reference and validation reports |

AVLite loads `__init__.py` and `settings.py` from the repository root.

## Documentation

[Documentation index](docs/README.md): architecture, task API, perception,
parking and experiment reports. See [contributing](CONTRIBUTING.md) for code
conventions and [API boundaries](docs/api.md) for supported imports.
Changes are recorded in the [changelog](CHANGELOG.md).

## License

[MIT](LICENSE).
