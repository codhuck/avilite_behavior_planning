# Choosing when to leave a bay

13 December 2026. AVLite core `d631c09`, plugin based on `81cbb0f` with local
changes on `research/diffusion-planning`. The run manifests list file hashes.

## What the experiment measured

At one second the car is stationary with a WAIT request. Two continuations
start from the same Linux process snapshot. When approaching a bay, the car
can wait for a parked vehicle to leave or prepare to use a second bay further
along. When leaving a bay, it can wait for a vehicle to pass or request an
earlier departure through the normal motion checks. Preparing takes six
extra seconds when the planner is busy. Requests can still fail or be cancelled.

Each motion uses a target speed of 3 m/s, a deadline at 27 s and a cutoff
at 36 s. We check contacts and boundaries for another two seconds after
arrival. Success in the tables means completing by the deadline without
either violation. There is no traffic rule score. Reaching a bay in this
test does not require a complete parking maneuver.

Six 60 m OpenDRIVE segments provide the lane geometry. Each has a synthetic
service strip and one scripted vehicle. Town01, Town03 and Town04 provide
96 training states, Town05 provides 32 validation states, and Town06 and
Town10HD provide 64 test states. Each traffic seed occurs in one split,
with two readiness states and both a clean and a disturbed observation.
The 48 seeds give 192 decision points. Two requests and two repeats per
point produced 768 BasicSim drives. All repeat pairs matched.

## Selection on the two held-out layouts

The model sees road geometry, relative track information, observation age,
ego speed, time left, current action, action age and planner readiness.
Traffic scripts, release times, map identifiers, future observations and
outcome labels are excluded. Only readiness varies among the three status
features here. The scene model omits all three.

The direct model regresses utility. The transition model estimates the
probability of starting, time to start, conditional success, travel time
and adverse events using logistic and ridge regressions. Each request has
its own coefficients. A contact or boundary violation costs one point.
A miss earns zero. Success earns one plus up to 0.25 for unused time.
We selected regularization on Town05 by mean utility, breaking ties by
Brier score. All three models selected 5 from 0.5, 5 and 50.

| Selection | Bay / 32 | Exit / 32 | Total / 64 | Contacts | Timeouts |
| --- | ---: | ---: | ---: | ---: | ---: |
| Always wait | 14 | 8 | 22 | 0 | 16 |
| Always prepare | 23 | 11 | 34 | 1 | 10 |
| Prepare if ready | 23 | 12 | 35 | 1 | 12 |
| Scene features only | 23 | 8 | 31 | 0 | 16 |
| Direct utility | 23 | 8 | 31 | 0 | 16 |
| Transition model | 23 | 8 | 31 | 0 | 16 |
| Best recorded alternative in hindsight | 27 | 13 | 40 | 0 | 15 |

The three fitted models made identical choices. In five of the 15 test
pairs with a clear winner under both readiness settings, the better
request changed. The transition model changed its choice in none of
the 32 pairs. It used the second bay on every approach. Training the
transition model on just the other family with a fixed penalty of 5
gave 22/32 on approaches and 11/32 on exits, with one exit contact.
There is no demonstrated benefit from modeling transitions here.

## Transfer checks

A 200 ms track delay reduced on-time outcomes from 17 to 8 for bay
approaches and from 7 to 0 for exits, each out of 24 matched alternatives
across all six layouts. The other disturbances were a combined position
and speed bias, invalid frames, and a missing track with a valid frame.
Each disturbance used its own matched traffic seeds. No camera or LiDAR
detector ran. Collision scoring used the original vehicle positions.

A separate departure check projects approaching traffic along the lane.
It retains a missing rear track until the vehicle is seen clear. It
assumes a one-way stream at constant speed and adds margins for startup,
an interruption, a possible speed underestimate and occupancy after arrival.
It runs only before departure. We added it after looking at failures, so
the following comparison is a regression test.

| All 96 exits, both requests | Contacts | On time / 192 | Timeouts |
| --- | ---: | ---: | ---: |
| Original | 12 | 62 | 63 |
| Additional gap check | 0 | 53 | 80 |

Six outcomes improved and 15 lost the deadline. For instance, an
immediate request in Town06 seed 5101 with clean observations and
a ready planner started after 20.6 s instead of 0.1 s. The run timed
out. The additional check remains experimental.

With the check enabled on exits, the frozen transition model and readiness
rule each achieved 31/64 without contacts. We also ran the frozen model
online in BasicSim at the checkpoint. All 64 drives matched their recorded
continuations, including telemetry. Separate processes have different task
UUIDs and wall-clock command creation times. The checker verifies raw
checkpoint hashes before aligning these fields. Request numbers, simulated
timestamps and RNG state must match.

CARLA 0.9.16 ran both fixed alternatives in eight selected conditions
with a fresh reset per drive. The Audi A2 drove on a flat test surface
with projected geometry and scripted traffic. Four of 16 drives met
the deadline, ten finished late, and both delayed Town10HD bay attempts
timed out. There were no contacts or boundary violations. This check
covers the original execution layer only. The learned selector and new
gap check have only run in BasicSim.

## Reproduction

Run from the plugin root on Linux with AVLite, the CARLA Python API and
the six named OpenDRIVE files. Pick a fresh output directory. The last
command needs a dedicated CARLA server because it changes the world.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
out=$(mktemp -d)
maps=../external/CARLA_0.9.15/CarlaUE4/Content/Carla/Maps/OpenDrive
python tools/check_behavior_transfer.py --maps "$maps" --output "$out/matrix"
python tools/train_behavior_transfer.py --matrix "$out/matrix" --output "$out/fit"
python tools/check_guarded_transfer.py --matrix "$out/matrix" --output "$out/guarded"
python tools/check_transfer_policy.py --matrix "$out/matrix" --guarded "$out/guarded" \
    --fit "$out/fit" --output "$out/verified"
python tools/check_behavior_transfer_carla.py --matrix "$out/matrix" --output "$out/carla" --port 2100
```
