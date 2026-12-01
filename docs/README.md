# Documentation

Start with [installation](../README.md), then choose the guide for your task.
Compatibility with stock AVLite and the proposed core changes is described in
[executor compatibility](executor-compatibility.md).

## Using the plugin

| Task | Guide |
| --- | --- |
| Run road or race planning | [Installation and profiles](../README.md) |
| Select or switch planners | [Task coordination](task-coordination.md) |
| Configure road behavior | [Behavior tree](behavior-tree.md) |
| Park in a selected space | [Parking](parking.md) |
| Drive to a parking space | [Parking missions](missions.md) |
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
- [Physical mission recovery](physical-missions.md)
- [Validation reports](validation/README.md)
- [Research notes](research/README.md)
- [Core proposals and meeting follow-up](proposals/README.md)
- [Development history](history/development-history.md)

Dated reports describe the revisions and environments listed in each report;
they are not a claim that every configuration has been tested on the latest code.

- [Historical sensor collection and training workflow](history/sensor-development.md)
