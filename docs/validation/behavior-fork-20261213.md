# Choosing a road before a queue

The [earlier turn](behavior-shortcut-20261213.md) still passed through
the same queue. This experiment adds a separate path before the merge
and asks two questions. When does the extra path save a deadline?
How much of the gain survives a delay in preparing the path?

## What changed

The [CARLA trial](../../scenarios/traffic_fork.py) adds a surveyed path
and a turning area on the existing flat OpenDRIVE test pad. The extended
drivable area is an AVLite polygon. There is no new street in a CARLA town.
The two paths have the same start, endpoint and terminal heading. A turn
is possible only at the upstream yield stop. The traffic vehicles follow
scripts with forward motion in two known lanes. Their poses are available
to the evaluator. AVLite uses the simulator ego pose, known road geometry,
camera and LiDAR crossing evidence, and LiDAR tracks.

The [road policy](../../planning/traffic_fork.py) compares a lead vehicle
moving at its observed speed with a travel time estimate based on distance,
curvature, cruise speed, terminal braking and any outstanding preparation.
A stopped lead has no known departure time. The policy prefers the main
road when it expects to arrive on time, or when the estimated benefit
of a detour is at most 0.25 s. The main road retains the previous local
bend strategy and its fixed 24 s turn trigger. Only the upstream road
choice and scoring use each trial's deadline.

An estimate never grants permission to turn. The car must be stopped.
The old crossing checks still apply. The [LiDAR check](../../perception/fork_entry.py)
requires road returns across three strips. Raised returns within the
forward corridor veto admission, including ambiguous readings. Six
consecutive clear scans and six confirmations of separation from two
fresh tracked lanes are required. After waiting, the car checks again.
AVLite also checks its path and ability to stop before switching.

While on the branch, the controller blocks positive acceleration on the
first invalid scan, during reacquisition and on excessive path error.
A stronger braking request survives this override. The branch has its own
cruise tuning. Both roads begin terminal braking at 0.68 m to allow for
lag. The completion test still requires a stop within 0.8 m of the goal.
The measured effect includes the route and its controller.

## Interpreting a warning

An early risk flag records a predicted delay or an unknown clearance time.
It can be wrong. The stricter flag asks whether even a straight line
to the 0.8 m goal region at 3 m/s would take too long. It ignores
acceleration, braking and obstacles. This gives a sufficient condition
for missing the deadline under the cap. The absence of this flag does
not guarantee success. Both timestamps retain the first triggering frame.
Neither flag relaxes a traffic constraint.

## Comparisons

- Each of 24 traffic configurations has a main-road run, an adaptive run
  and a run that prefers the branch whenever admission succeeds. Six
  delayed configurations also omit the wait from the initial estimate
  while paying the same wait if they request the branch.
- Thirteen configurations were used during development. Eleven further
  configurations stress visibility, readiness and motion on the same pad.
  Development and stress cases share geometry and some traffic scripts.
- The [preparation comparison](../../scenarios/fork_preparation.py) has
  16 pairs. One arm starts a timer at the stopped decision. The other
  can start the timer after three recent observations of the leader
  with a clear approach. Only readiness of the static path carries over.
  The delays of 0.5 and 1.0 s are simulated. No asynchronous worker,
  learned model or diffusion inference runs in these trials.
- A successful run must finish by its own deadline with no contact,
  overlap or road exit. The audit requires at least 1 m traffic clearance
  and 0.5 m boundary clearance, at most 0.5 m centreline error and
  at most 3 m/s. Clearances use swept polygons between 50 ms samples.
  The 45 s horizon counts as a miss for an unfinished drive. Time
  differences use pairs where both vehicles finish.

## Results on the extended pad

| Policy | Development | Additional conditions | Total within deadline and limits |
|---|---:|---:|---:|
| Main road | 1/13 | 2/11 | 3/24 |
| Adaptive choice | 9/13 | 4/11 | 13/24 |
| Prefer branch when admitted | 9/13 | 4/11 | 13/24 |

For the four original slow leads the main road took 26.85, 32.45,
30.85 and 31.75 s. Both ways of selecting the branch took 23.85 s
on all four. Across the 21 pairs with two finishes, adaptive choice
saved a median 3.20 s relative to staying on the main road. It gained
no additional on-time finishes over preferring an admissible branch.
One persistent obstacle left both branch policies waiting at 45 s.

The six additional delay-blind controls and their adaptive counterparts
each met two deadlines. Across the 78 drives, the strict warning preceded
all 47 missed deadlines by a median 12.70 s, with no false certificates.
The risk estimate also warned on one timely main-road run. Both figures
are descriptive. Each condition has one drive per policy.

Two delay-blind controls exceeded the 3 m/s cap after a delayed return
to the main corridor. The peaks were 3.019 and 3.063 m/s. The original
audit writes the tables and exits with a failure for this violation.
There were no recorded contacts, overlaps or departures from the allowed
area. Four runs reached the horizon without a finish. The stricter
[release governor](../../scenarios/fork_release.py) is a separate
experiment. It reduces the acceleration request using the measured
speed increase after the lead constraint is lifted. Both original
violations remain in the comparison.

All eight release runs finished without a physical violation. The two
offending cases peaked at 2.899 m/s on repeat and still took 30.05 s.
The other six controls kept their original arrival times. All eight
missed their deadlines. The release experiment changes the speed
response only on the original corridor after the following limit clears.
It is available through the separate release runner.

## Simulated preparation delay

Early preparation met 9 of 16 deadlines compared with 2 of 16 when
preparation began at the stopped choice. The median paired saving was
0.60 s. The original four slow leads gained 4 timely finishes at 0.5 s
delay and 1 at 1.0 s. Three warm runs took 24.05 s at the longer delay.
Those runs count as misses. All 32 runs satisfied the physical checks.
The strict flag preceded only 12 of 21 misses. A vehicle may already be
in the goal region while still braking. Straight-line distance alone
cannot identify this source of lateness.

## Reproduction

Use a dedicated CARLA 0.9.16 instance with rendering enabled. Loading
the pad replaces the current world. From the plugin directory, run the
following commands in order with a Python environment containing AVLite,
the CARLA bridge and client, NumPy, SciPy, OpenCV, Shapely and pytest.

```bash
python tools/check_traffic_fork.py --port 2290 --output /tmp/avlite-roads
python tools/audit_traffic_fork.py /tmp/avlite-roads
python tools/check_fork_preparation.py --port 2290 --output /tmp/avlite-preparation
python tools/audit_traffic_fork.py /tmp/avlite-preparation --schedule
python tools/check_fork_release.py --port 2290 --output /tmp/avlite-release
python tools/check_fork_release.py --output /tmp/avlite-release --audit-only
python -m pytest --rootdir=.. --import-mode=importlib -q tests/test_traffic_fork.py
```

Use fresh directories for a changed case list or changed source. An
interrupted runner can resume from matching complete drives. The
[audit](../../tools/audit_traffic_fork.py) checks the manifest, replays
the observations and decision logic from telemetry, compares scripted
poses, and reprocesses the saved sensor pairs at selected frames.
It writes per-drive results to `results.csv`, paired comparisons to
`pairs.csv` and trace hashes and summaries to `audit.json`.
The ordinary plugin profile is unchanged.
