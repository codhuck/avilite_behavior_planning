# Imports and API boundaries

AVLite imports this repository as `avlite.plugins.avlite_behavior_hdmap`.
Strategy subclasses register with the existing AVLite registries. The root
`__init__.py` exposes the strategies and the established task entry points.

## Application entry points

| Purpose | Entry points |
| --- | --- |
| Planner selection | `PlanningCoordinatorTask`, `PlanningConfiguration`, `SelectPlanningStrategy` |
| Explicit stack replacement | `PlannerSwitchTask`, `SelectPlanningStack`, `PerceptionSwitchTask`, `SelectPerceptionStack` |
| Parking | `ParkingTask`, `ParkingRequest`, `ParkingType`, `ParkingMissionTask`, `ParkingMission` |
| Observations | `EnvironmentObservation`, `EnvironmentMarker`, `TrafficSignal`, `CrossingOccupancy`, `ObservationCapability` |
| Configuration | `PluginSettings` |

For example:

```python
from avlite.plugins.avlite_behavior_hdmap import PlanningCoordinatorTask
```

The event lifecycle and stopped-handover requirements are specified in
[task coordination](task-coordination.md). Observation freshness and capabilities
are specified in [environment observations](environment-observations.md).
Importability alone does not imply support on every executor; check
[executor compatibility](executor-compatibility.md).

## Experimental mission APIs

Use explicit module imports in new integrations:

```python
from avlite.plugins.avlite_behavior_hdmap.execution.adaptive_mission import (
    AdaptiveMissionTask,
    MissionSkills,
    SkillReport,
    SkillRequest,
)
from avlite.plugins.avlite_behavior_hdmap.planning.task_model import MissionModel
from avlite.plugins.avlite_behavior_hdmap.planning.task_planner import ContingentTaskPlanner
```

`missions/` contains the physical continuation experiment: completion models,
contracts, decision credit and recovery policies. `scenarios/` contains scenario
specifications, backends and evaluation. These modules are experimental and
carry the restrictions documented in their respective guides. In particular,
the physical continuation experiment uses a fixed vocabulary of surveyed sites.
It is not a general-purpose urban mission planner.

Earlier root-level mission exports remain available for compatibility. New
research helpers should stay in their owning modules rather than expanding the
root namespace. Existing exports must not be removed as a formatting change.

## Internal code

Underscore-prefixed methods and attributes are implementation details. CLI tools
under `tools/` are programs, not an import API. They remain inert when AVLite's
recursive plugin discovery imports them. Optional simulators and model downloads
must not run during discovery.

The standalone `avlite_signal_perception` package is a separate distribution.
Its wheel contains the classifier, not this entire AVLite plugin. The plugin is
installed from its repository or [release archive](community-plugin.md).
