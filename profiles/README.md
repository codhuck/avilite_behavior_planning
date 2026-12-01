# Profile reference files

These YAML files preserve settings used in earlier road, race and sensor runs.
They are reference snapshots, not ready-to-run configurations for every checkout.
Relative route paths may refer to the original AVLite development workspace.
Plugin-name locators resolve only in AVLite's managed plugin directory.

Generate a profile with resolved paths instead:

| Use | Command or guide |
| --- | --- |
| Road or race in BasicSim | `python tools/prepare_coordinator_profile.py --mode road --output /path/to/road.yaml` |
| Drive-to-parking mission | `python tools/prepare_mission_profiles.py --output-dir /path/to/new-profiles` |
| CARLA camera/LiDAR | [Classifier setup](../docs/perception/classifier.md) |

Run commands from the repository root. Generators refuse to replace existing
profiles. `sensor-road-trained.yaml` is the input template used by `install.py`;
its plugin, map, route, survey and telemetry paths are resolved by the generator.
Empty `sensor_signal_geometry` selects the bundled Town10 survey.

The [recommended root profile](../avlite-behavior-hdmap.yaml) is the profile
imported by AVLite's plugin manager. It is separate from these reference files.
