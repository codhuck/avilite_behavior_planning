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

The [rule-based behavior baseline](rule-behavior.md) uses
`execution.behavior_task.RuleBehaviorTask`, `BehaviorSkills` and
`execution.behavior_skills.RouteBehaviorSkills`. These are explicitly configured
module APIs, not replacements for the default road/race profiles.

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

The [computation/motion experiment](compute-motion.md) uses
`execution.compute_task.ComputeParkingTask`,
`planning.computation.JointComputeScheduler` and
`planning.computation.RuntimeModel`. These are opt-in experimental module APIs.
They do not change the default road/race dispatcher. The separate
[CARLA experiment](diffusion-carla.md) covers a controlled parking pad with
simulator observations; it is not a general CARLA sensor integration.

`planning.diffusion_scheduler.DiffusionComputeScheduler` supplies trained
categorical diffusion proposals to `ComputeParkingTask`. It requires an explicit
checkpoint and uses NumPy at runtime; PyTorch is only needed by the training tool.
See [diffusion behavior selection](diffusion-behavior.md) for artifacts and limits.

`planning.temporal_diffusion.TemporalDiffusionScheduler` adds a separately trained
completion predictor and optional measured budget table. Modes are
`guided_diffusion`, `guided_classifier` and `adaptive_diffusion`; the latter needs
calibration matching both model hashes. See [temporal diffusion](temporal-diffusion.md).

`planning.execution_survival.ExecutionSurvivalModel` predicts remaining maneuver
seconds from observed prefixes. `ExecutionClock` provides an optional causal
rate adjustment. `planning.survival_guidance.SurvivalGuidedScheduler` uses the
same forecast with diffusion, classification or exact candidate enumeration.
Pass the predictor as `forecast_model` to `ComputeParkingTask.configure` to emit
monitoring events; this does not replace its motion policy. See
[execution survival](execution-survival.md) for the domain and fitting protocol.

`execution.dynamic_clearance.DynamicClearanceTask` is an independent synchronous
motion guard for current `MovingFootprint` observations. See
[dynamic traffic](dynamic-traffic.md) for its prediction assumptions, freshness
checks and live CARLA runner. It is opt-in and does not change the road dispatcher.

`planning.mission_diffusion.DiffusionMissionPlanner` supplies sequence proposals
and causal recourse to `AdaptiveMissionTask`. `planning.mission_recourse` owns
the latent outcome fitting and finite policy evaluator. See
[mission diffusion](mission-diffusion.md); these are optional module APIs, not
new default strategies.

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
