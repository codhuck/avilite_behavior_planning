# A blocked detour after the turn

This opt-in experiment extends the [choice before a queue](behavior-fork-20261213.md).
The car has already entered the detour when another vehicle blocks it.
The test asks whether AVLite can reach the same goal by rejoining the original road.
The previous recordings and the normal driving profiles are unchanged.

## What the car can do

1. Stop. The usual LiDAR gate still checks near-field coverage and obstacles.
   Once the car takes the detour, [a second check](../../perception/fork_obstruction.py)
   treats six or more elevated returns within 2.5 m of the centreline, 14–25 m
   ahead along the path, as an obstruction. This can stop the car earlier.
   An empty cloud provides no clearance.
2. Reconsider the route while yielding. The [gate](../../planning/fork_recovery.py)
   needs 40 consecutive occupied frames at 20 Hz. Missing observations reset
   the count. A clear detour can reopen through the existing interlock.
3. Check a forward exit from the measured stopped pose. The candidate follows
   two opposing circular arcs and a common tangent into the original route.
   It must fit inside the predeclared road polygon with room for the body,
   tracking error and boundary clearance. A retained-steering braking check
   sets the admission speed. No reverse gear or off-road shortcut is available.
4. Confirm the exit for six consecutive frames at rest. A separate LiDAR scan
   checks the candidate. The same two fresh lane tracks must leave at least
   1 m of estimated clearance over five seconds of travel plus the stopping
   distance. An unresolved track or conflict vetoes the change.
5. Install the route only after the live AVLite route check accepts it.
   The [trial](../../scenarios/fork_recovery.py) keeps the physical obstruction
   on the old road. A new throttle limit accounts for residual acceleration.
   The active road still has a scan and lateral-error interlock. Only one
   return is allowed per run.

The first road choice uses the original camera and LiDAR crossing gate.
After the turn the forward camera can lose sight of that crossing. The return
uses the candidate's LiDAR coverage and lane tracks. The simulator provides
the ego pose. The policy receives neither future release times nor actor poses.
The fixtures use scripted traffic on a flat CARLA OpenDRIVE pad. The joining
geometry is specific to this surveyed road and its mirror. The optional
connector is part of the permitted polygon in **both** arms from the start.

## How to reproduce

Use a dedicated CARLA 0.9.16 instance with rendering enabled for the camera.
The test loads a world and advances it synchronously. Run from the plugin root
in an AVLite environment with the matching CARLA Python client.

```bash
python tools/check_fork_recovery.py --output /tmp/avlite-return --port 2290 \
    --case persistent-recover --case persistent-wait
python tools/check_fork_recovery.py --output /tmp/avlite-return --port 2290
python tools/audit_fork_recovery.py /tmp/avlite-return
python -m pytest --rootdir=.. --import-mode=importlib -q tests/test_fork_recovery.py tests/test_traffic_fork.py
```

The [recorder](../../tools/check_fork_recovery.py) resumes completed cases
when the source manifest matches. The [audit](../../tools/audit_fork_recovery.py)
requires the complete matrix. It replays tracks and decisions, checks saved
sensor pairs, reconstructs the path from the stopped pose and measured vehicle
size, and checks swept bodies against the road and scripted traffic.
The stop tolerance is 0.8 m at no more than 0.02 m/s. Limits are 3 m/s,
0.5 m cross-track error, 0.5 m boundary clearance and 1 m traffic clearance.
A car still waiting at 45 s counts as unfinished. The deadline remains 24 s.

## Findings

The final matrix contains 30 drives. In ten matched conditions the return
policy finished seven times and waiting finished three times. Each met the
24 s deadline once. Four additional drives preferred the branch whenever
permitted, one tested earlier detection alone, and five varied obstruction
onset. All 30 met the physical limits above. Across 24,075 ticks the smallest
traffic gap was 3.331 m and the largest path error was 0.137 m. We checked
168 saved sensor pairs. Each condition was run once per policy. This small
comparison measures completion on the fixture, without establishing a
general improvement in punctuality.

With the obstacle inserted at 4 s, the car detected it at 4.10 s, stopped
2.24 m along the detour and changed routes at 16.65 s. It stopped at the goal
at 41.20 s. The old policy, fixed branch preference and extended detection
alone all waited until logging ended. This was a recovery, still late.

A sweep moved the same obstruction from 4 to 7 s in 0.5 s increments.
On the original network the last successful sampled stop was at 2.98 m
(4.5 s onset). The next stop was at 3.56 m. None of the tested forward
connections fit from there. These distances describe the sampled poses,
not a switching threshold. With a surveyed connector available from the
outset, the 7 s case rejoined from 7.40 m and finished at 44.20 s.

When the obstruction cleared at 11 s, both strategies used the original
detour. Earlier braking cost 3.20 s in that pair. With a stationary queue
the car remained stopped. A one-second LiDAR dropout on the return triggered
braking on the first missing scan. After reacquisition the car finished at
40.80 s. A three-second outage while waiting exposed a tracking limitation.
The lead advanced about 3.94 m beyond its last estimate, outside the 3.5 m
association gate. A new track appeared, but the lost lead still vetoed
departure. Letting an old track expire is insufficient evidence of a free exit.
