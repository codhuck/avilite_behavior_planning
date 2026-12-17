# Documentation

Start with [installation](../README.md), then choose the guide for your task.
Compatibility with stock AVLite and the proposed core changes is described in
[executor compatibility](executor-compatibility.md).

## Using the plugin

| Task | Guide |
| --- | --- |
| Review the plugin in BasicSim | [Urban replay and parking handover](review.md) |
| Run road or race planning | [Installation](../README.md) and [profiles](community-plugin.md#profiles) |
| Select or switch planners | [Task coordination](task-coordination.md) |
| Configure road behavior | [Behavior tree](behavior-tree.md) |
| Run follow/yield/bypass/parking selection | [Rule baseline](rule-behavior.md) |
| Park in a selected space | [Parking](parking.md) |
| Drive to a parking space | [Parking missions](missions.md) |
| Change the destination during a trip | [Passenger missions](passenger.md) |
| Use LiDAR for parking occupancy | [Sensor-supported parking](sensor-supported-parking.md) |
| Configure camera and LiDAR perception | [Detector](perception/sensors.md), [classifier](perception/classifier.md) |
| Run and replay scenarios | [Scenario format](scenarios.md) |
| Test STOP dwell and crossing behavior | [Regulatory scenarios](regulatory-scenarios.md) |
| Compare runs and investigate failures | [Scenario lab](scenario-lab.md) |

## Developing integrations

- [Architecture](architecture.md)
- [Imports and API boundaries](api.md)
- [Environment observations](environment-observations.md)
- [AVLite integration and release archives](community-plugin.md)
- [Tests and local checks](testing.md)
- [Contribution conventions](../CONTRIBUTING.md)

## Research and project records

Adaptive mission planning is experimental. Its decision models and surveyed
layouts are separate from the road/race profiles above.

- [Adaptive missions](adaptive-missions.md)
- [Mission suffix planning](mission-diffusion.md)
- [Physical mission recovery](physical-missions.md)
- [Motion and computation scheduling](compute-motion.md)
- [Moving maneuver handover](moving-handover.md)
- [Behavior-plan repair during execution](plan-repair.md)
- [Diffusion behavior selection](diffusion-behavior.md)
- [Refined diffusion selector](diffusion-refinement.md)
- [CARLA diffusion experiments](diffusion-carla.md)
- [Urban diffusion route recourse](urban-recourse.md)
- [Remaining execution time](execution-survival.md)
- [Paired computation and motion benchmark](compute-benchmark.md)
- [Completion guidance](temporal-diffusion.md)
- [Fresh completion data and ensembles](completion-generalization.md)
- [Validation reports](validation/README.md)
- [Research notes](research/README.md)
- [Core proposals and meeting follow-up](proposals/README.md)
- [Development history](history/development-history.md)

Dated reports describe the revisions and environments listed in each report;
they are not a claim that every configuration has been tested on the latest code.

- [Historical sensor collection and training workflow](history/sensor-development.md)

- [Behavior-choice scenarios](behavior-choices.md): fixed BasicSim/CARLA cases for
  waiting, bypass, yielding, parking and interrupted planning.
