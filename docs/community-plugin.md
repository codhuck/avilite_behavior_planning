# AVLite integration

Tested with AVLite 0.6.7 at commit
`1df512a3718d78a4d737e07178a9db03cf5d4f05`.

## Plugin layout

The repository root is the plugin package. `__init__.py` exports the strategies;
`settings.py` defines their settings. AVLite registers the subclasses when it
loads the package.

| Path | Contents |
| --- | --- |
| `planning/` | Road and race strategies and planner dispatcher |
| `parking/` | Parking planner/controller, search, occupancy and view selection |
| `perception/` | Sensor detector, observation contracts and regulatory geometry |
| `execution/` | Tasks, handovers, commands and runtime adapters |
| `missions/` | Experimental completion models, recovery policies and contracts |
| `scenarios/` | Scenario schemas, backends, replay and evaluation |
| `avlite_signal_perception/` | Independent traffic-light classifier package |
| `profiles/`, `data/` | Settings, routes, signal survey and coordination fixtures |
| `tools/`, `tests/` | Setup, scenario runners and regression tests |
| `docs/validation/`, `docs/research/`, `docs/history/` | Results, study notes and earlier development records |

The registry name is `avlite-behavior-hdmap`; the import namespace is
`avlite.plugins.avlite_behavior_hdmap`. `requirements.txt` also installs the
independent `avlite-signal-perception` Python package.

## Python imports

Import public strategies from the plugin root:

```python
from avlite.plugins.avlite_behavior_hdmap import ParkingTask, PlanningCoordinatorTask
```

Configuration class names and the recommended profile are unchanged. Internal
modules now live in the directories above; for example, `coordinator.py` is
`execution/coordinator.py` and `sensor_perception.py` is `perception/detector.py`.
Scripts that imported these internal modules need the new paths. Restart AVLite
after updating so Python does not retain modules from the previous layout.

## Runtime adapters

Use these classes with stock AVLite:

| Class | Added behavior |
| --- | --- |
| `BehaviorPlanningPipeline` | Route, reset and perception updates for all stages |
| `PlanningSyncExecuter` | Startup task event, simulation timestamps and fresh planning/control after handover |
| `BehaviorStanleyController` | Velocity-integral reset and throttle clamp at a zero-speed target |
| `PlanningBasicSim` | Reverse commands, braking before gear changes and a standstill speed floor |

The adapters subclass AVLite interfaces; installation does not modify core
files. On development cores that already provide `DirectionalAckermannCommand`,
the plugin reuses that class for compatibility with the CARLA bridge.

AVLite 0.6.7 scans Python files recursively. Tools skip their imports when loaded
under `avlite.plugins.*`, keeping CLI setup out of strategy discovery. Direct
execution and normal test imports are unaffected. AVLite excludes `tests/`.

## Profiles

`avlite-behavior-hdmap.yaml` is the recommended profile. It registers only this
plugin, refers to AVLite's bundled map assets and uses the install-name sentinel.
The profile generators resolve paths for checkouts outside the managed plugin
directory. Regenerate those profiles after moving a checkout.

The custom parking and planner-selection dialogs require the development GUI.
On stock AVLite, use plugin settings or the task API. CARLA sensor and parking
experiments also require the bridge interfaces described in their setup guides.

Use `python tools/review.py --gui parallel` for the surveyed approach. AVLite
0.6.7 creates its global plot even when hidden and only recognizes built-in
global planner names. The review launcher omits that pane for the plugin's
road and surveyed planners in the child process. The local XY plot stays
available. The race example uses the standard visualizer unchanged.

For a persistent race profile, run the following in a source checkout.

```bash
python tools/prepare_coordinator_profile.py --mode race \
  --output ~/.config/avlite/community-race.yaml
python -m avlite
```

Select **community-race**, click **Reload Stack**, then **Start**.
If you set `AVLITE_CONFIG_DIR`, write the profile there instead.
The generator refuses to replace an existing profile.

The [recommended profile](../avlite-behavior-hdmap.yaml) uses AVLite's bundled Yas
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
See [task coordination](./task-coordination.md) for the API and
[executor compatibility](./executor-compatibility.md) for ordinary sync and
paused threaded execution on the local development core.
Parking missions also support ordinary Sync with the proposed task lifecycle
patch; stock AVLite 0.6.7 continues to use the compatibility adapter.

Sensor results use an optional [environment observation contract](./environment-observations.md).
Road planners check for signal/crossing capabilities; generic object detection
alone is insufficient. The shared-core interface remains a proposal.

## Packaging

For a colleague reviewing the [BasicSim examples](review.md), build the
smaller archive and test it from a separate directory.

```bash
python tools/build_community_release.py --review ../avlite-review.zip
python -m zipfile -e ../avlite-review.zip ../avlite-review
(cd ../avlite-review/avlite-behavior-hdmap && python tools/review.py)
```

The archive uses the review guide as its README. It includes runtime source,
example data and the tools for these checks. It excludes the vehicle observer,
recordings, research reports, training sets and model weights. It is intended
for BasicSim review only.


Build a standalone archive from the plugin directory:

```bash
python tools/build_community_release.py /path/to/releases/avlite-behavior-hdmap.zip
```

The output must be outside the plugin directory. The builder refuses to replace
an existing file and includes a SHA-256 source manifest. Caches, build outputs,
logs, virtual environments, local scratch files and downloaded ONNX models are excluded; bundled classifier NPZ files are
included. Install dependencies and fetch optional models on the target machine.

The plugin is listed in the community catalog. `.avlite-registry.yaml` contains
its registry metadata. Compatibility results and standalone verification
commands are in [testing.md](testing.md).

The builder uses explicit source-file and directory lists in
`tools/build_community_release.py`. Add a new top-level source directory there
when needed. Archive timestamps and permissions are normalized so identical
source files produce the same archive hash with the same Python/zlib toolchain.

To inspect an archive without installing it:

```bash
python -m zipfile -e /path/to/releases/avlite-behavior-hdmap.zip /path/to/new-check
python /path/to/new-check/avlite-behavior-hdmap/tools/check_repository.py
```

`check_repository.py` checks local documentation targets, shipped script paths in current guides,
and root export declarations. Remote URL availability and Markdown heading anchors are outside
this offline check.
