# RGB/LiDAR perception

`SensorRegulatoryDetector` publishes traffic-signal and crossing observations
from RGB images and LiDAR. `SensorTelemetryTask` records these observations.
Use [classifier setup](classifier.md) to install optional weights and generate a
CARLA profile. Run commands from the plugin repository, not the AVLite source tree.

## Inputs and outputs

The detector consumes RGB pixels, non-semantic LiDAR points, camera calibration,
sensor transforms, acquisition timestamps, ego pose and static HD-map geometry.
It produces an `EnvironmentObservation` and a compatibility
`RegulatoryObservation`. The planners consume these observations through the
perception model. See [environment observations](../environment-observations.md)
for field meanings, capabilities and freshness rules.

YOLO detects people, vehicles, bicycles, traffic lights and STOP signs. LiDAR
returns associated with a detection estimate its position. If LiDAR misses a
person, visible feet can be projected onto an observed local ground plane;
telemetry labels this `camera_ground_plane`. Cropped feet or an unobservable
plane do not establish that the crossing is empty.

## Traffic signals

The default `trained_rgb` backend classifies projected signal-head crops with a
bundled RGB MLP. The optional `autoware` backend uses detector proposals and a
MobileNet classifier. The earlier aperture backend remains specific to vertical
three-lamp CARLA heads. Model shapes, thresholds and custom classifier registration
are described in [classifier setup](classifier.md).

The static survey associates heads with OpenDRIVE signal IDs. It contains geometry,
not dynamic light states. The detector checks survey/map consistency before
using that association. Green requires fresh confirmations; surveyed redundant
heads must agree. Unknown and conflicting states do not grant permission.

## Crossing occupancy

LiDAR foreground in the crossing blocks passage even when object classification
misses it. Clearance requires observed ground coverage across the route-conflict
area, including the configured lateral approach margin, and sustained clear
observations. Missing coverage remains unknown. The optional tracker estimates
motion from successive detections.

## Time and provenance

Sensor profiles require `required_observation_origin: sensor`. CARLA ground-truth
or untagged legacy observations cannot satisfy this policy. The detector retains
the oldest contributing acquisition time through inference. Missing, repeated,
misaligned, dark or invalid frames cannot become fresh clear observations.

Set `sensor_clock_offset` only for a known sensor-to-runtime clock mapping. The
default simulation anchor cannot identify an already delayed first packet. See
[the capture-time contract](../environment-observations.md#capture-time).

Do not enable `CarlaRegulatoryTask` or ground-truth detection/tracking in a sensor
profile. The generated profile uses `SensorTelemetryTask` for logging. Only one
client should advance the synchronous CARLA world.

## What still comes from the map

The route, lane topology, crossing polygons, STOP locations and signal identities
remain map inputs. The demo also uses CARLA ego localization. STOP detections are
recorded while the conservative mapped STOP rule remains active. Dynamic signal
state and crossing occupancy come from sensors, with no ground-truth fallback.

The bundled survey covers Town10. Changing the map requires a matching survey
and calibration. The shipped model has not been validated for real-road use;
arrow signals, single-head junctions, night/rain and localization errors need
separate evaluation.

## Checks and development records

Run the standalone tests described in [testing](../testing.md). Those tests
exercise contracts and fusion with fixtures; they do not measure deployment
accuracy. Dated CARLA and sample-image results are in
[perception validation](../validation/perception.md).

The [historical development workflow](../history/sensor-development.md) records
collection, training and evaluation from the parent workspace. Its commands are
not a standalone plugin installation procedure.
