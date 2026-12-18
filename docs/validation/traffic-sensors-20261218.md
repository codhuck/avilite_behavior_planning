# CARLA traffic checks

These checks exercise the rule-based behavior task. The ego car is an Audi A2 in CARLA 0.9.16. The main runs used the local development checkout of AVLite (base version 0.6.6). The BasicSim review uses stock AVLite 0.6.7.

## Two-lane course

A previous run with three oncoming cars stopped a second time after the traffic had cleared. The car was partway into the bypass. At x = 10.00 m in the repeat run, 55 LiDAR returns inside the Audi's footprint fell in the conflict zone. There were no external returns in that zone. Filtering the oriented footprint allowed the car to finish. The test for this filter also places an object just outside the footprint.

The table gives seconds to completion for a fixed pair of scripts. Each pair uses the same encounter trigger and the same background traffic. Actors follow scripted poses. The simulator integrates ego physics. A trigger at 9 m depends on ego progress, so the two runs can differ in absolute event time.

| Encounter | 3 m/s reference | 3 m/s sensors | 5 m/s reference | 5 m/s sensors |
| --- | ---: | ---: | ---: | ---: |
| Vehicle cuts in | 36.05 | 35.65 | 25.75 | 25.80 |
| Pedestrian emerges beyond a bus | 34.50 | 34.40 | 23.45 | 23.35 |
| Oncoming traffic during bus bypass | 39.20 | 39.15 | 36.30 | 36.25 |
| Lead vehicle brakes and restarts | 35.05 | 34.95 | 25.00 | 24.95 |
| Camera interruption during bypass | 37.80 | 37.85 | 29.50 | 29.50 |
| LiDAR interruption during bypass | 37.80 | 37.80 | 29.45 | 29.50 |
| Both paths blocked | hold | hold | hold | hold |

Twenty-four drives finished. In the four blocked runs the required outcome was a stationary hold over the last five seconds of a 15 s trial. No contacts or boundary violations were recorded. Both dropout tests removed a channel for about 2.5 s after the bypass began. The car had to stop, wait, then resume and finish. The reported times start at the first tick and use the timestamp of the last control step.

In the reference runs a geometric test uses the scripted actor positions. In the sensor runs the behavior task receives flags derived from a 64-channel LiDAR and a paired 640 × 360 RGB camera at 20 Hz. RGB checks image availability and contrast. LiDAR supplies the occupancy decision. Ego localization and sensor transforms come from CARLA. The detector assumes a flat road, a surveyed bus bay and known lane boundaries. It cannot classify an arbitrary street scene.

The 3 m/s setup has one background car and the 5 m/s setup has three. The oncoming case also has one or three opposing cars. Changing speed and traffic together prevents attribution of a time difference to speed alone. These are regression checks with one run per condition.

Three additional sensor runs used stock AVLite 0.6.7 at a target of 5 m/s. The oncoming case took 36.30 s, the hidden pedestrian case 23.35 s and the LiDAR interruption case 29.50 s. All three met the same criteria.

## Town10HD_Opt

A separate series used Traffic Manager, the urban control profile, simulator observations and seed 824. The table gives the minimum recorded clearance in metres. All eight drives reached the goal with zero ego contacts, occupied crossing entries, red-light entries or STOP violations. The first batch stopped after six completed drives. Both crowd runs were repeated on a fresh server. Only the eight completed run logs were counted.

| Scene | 6 m/s | 10 m/s |
| --- | ---: | ---: |
| Junction crossflow | 1.692 | 1.692 |
| Occluded crosswalk | 0.747 | 0.752 |
| Signal and dropout | 1.690 | 1.690 |
| Crosswalk crowd | 1.690 | 1.690 |

## Crossing with two sensors

The separate crossing test checks an RGB road patch and LiDAR occupancy. All 11 cases produced the expected outcome, seven completions and four holds. Of the 2,009 frames with an occupied crossing, both individual checks marked the area clear in 13 frames. The combined guard never authorized entry during occupancy. Only one run finished within 24 seconds. The audit replayed 27 saved raw pairs and checked the telemetry for all 7,741 frames.

## Reproduction

Start an idle CARLA 0.9.16 server with rendering enabled on port 2290. Use only a dedicated instance. These tools replace the map and step the simulation. Use a full checkout with the matching CARLA Python client installed and an unused output directory for each series.

```bash
python tools/check_traffic_sensors.py --port 2290 --output logs/traffic-pairs \
  --speeds 5 3 --sources sensors reference \
  --cases oncoming lidar_gap hidden_walker cut_in lead_brakes rgb_gap both_blocked
python tools/check_sensor_crossing.py --port 2290 --output logs/crossing-pairs
python tools/audit_sensor_crossing.py logs/crossing-pairs
python tools/check_urban_town.py --backend carla --port 2290 \
  --map "$(python -c 'import avlite, pathlib; print(pathlib.Path(avlite.__file__).parent / "data/Town10HD_Opt.xodr")')" \
  --control-profile urban --seeds 824 --speeds 6 10 \
  --cases junction_crossflow occluded_crosswalk signal_and_dropout crosswalk_crowd \
  --output logs/town-824
```

Check the per-run telemetry and the source fingerprint in each output directory. CARLA timing and the local core version can affect the result. No vehicle commands or on-road tests are part of this procedure.
