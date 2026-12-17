# When to leave the waiting lane

13 December 2026. AVLite core based on `d631c09`, plugin based on
`81cbb0f` on `research/diffusion-planning`, with local changes. The source
hashes are stored in each experiment manifest. See the
[configuration and commands](../rule-behavior.md#scheduling-a-pass-against-a-mission-deadline).

## What changed

The earlier policy missed the 80 s deadline twice. A pedestrian interrupted a
pass after the car had already moved out of the waiting lane. In the other
case, the oncoming vehicle accelerated during launch. By the time the car
could start again, it still had almost the entire trip ahead of it.

The new approach moves to a stop on the first 10 m shared by both routes.
While stopped, the car can wait for the bus or request an already checked
pass. A change of track still cancels a departure inside the refuge.
An interrupted maneuver can be reconsidered without another discretionary
wait once all checks pass again. The scheduler is a rule, with no learned
parameters and no access to departure times or upcoming crossings.

## BasicSim

Times below are seconds **after the 1 s checkpoint**. T means the car had
not finished at simulation time 80 s. C marks a collision. The clock runs
for another five seconds after arrival to detect late contacts.

| Case | Previous | Only scheduling | Only new path | Staged immediate | Staged scheduled |
| --- | ---: | ---: | ---: | ---: | ---: |
| Long stop | 39.75 | 41.25 | 35.00 | 31.80 | 49.30 |
| Slower opponent | 39.75 | 45.75 | 35.00 | 31.80 | 50.30 |
| Early bus departure | 56.30 | 59.05 | 53.80 | 47.70 | 41.30 |
| Bus leaves at 24 s | 52.65 | 54.15 | T | T | 49.30 |
| Small gap | 58.25 | 58.25 | 58.25 | 55.30 | 55.30 |
| Late pedestrian | T | T | 48.70 | C | 49.45 |
| Late acceleration | T | T | T | T | 69.30 |

The last two columns share the 4.20 m offset, approach and passed-section
check. With immediate launch, the car yielded while exposed and the opposing
car reached it at 73.35 s. The scheduled run waited in its lane through the
crossing. On the old path the timer alone still missed both deadlines.
The cost of waiting is visible on the long stop and slower opponent cases.

The first column comes from the [previous run](behavior-gap-20261213.md).
For each configuration, a stopped BasicSim checkpoint was forked for waiting
and requesting a bypass, each twice. Both decisions in a pair had identical
initial observations and random state. The table reports the bypass request.
It may lead to a pass, a wait or a return to FOLLOW. Across configurations
the observed inputs match after removing the declared remaining time.
These seven variants share one synthetic road. Repeats check determinism.

In the final BasicSim comparison there were 28 executions, including
the exact repeats. Waiting from the checkpoint finished on time in
three of seven cases. Allowing a scheduled pass finished on time in
seven. This second option includes the common approach even when no
pass occurs. The comparison does not isolate the value of the timer
and offers no positive examples for learning when to prefer waiting.

### Changing the deadline

On the staged 4.20 m path, changing just the advertised deadline from 80 to
40 s advanced the first launch recommendation in the long stop from 25.75 s
to 8.15 s. The vehicle arrived at 32.80 s. With the early departure, the
same initial decision led to arrival at 48.70 s. That run completed without
contact but missed its deadline. The acceleration case timed out. All three
kept the original 80 s evaluation horizon.

## Interrupted launches

Three extra BasicSim cases used the wider route and an opposing speed of
2 m/s. All started the pass around 26.75 s. A disturbance at 27.50 s
occurred while the car could still stop in its lane. Each request was
repeated from a single checkpoint. All three pairs matched exactly.

| Disturbance | Response | Seconds after decision |
| --- | --- | ---: |
| Bus starts moving | Stop, check the original lane, resume FOLLOW | 52.20 |
| Opposing vehicle slows to 1.5 m/s | Cancel, reassess, retry at 36.10 s | 59.45 |
| Pedestrian enters the crossing | Yield, reassess, retry at 41.40 s | 64.75 |

These tests cover early interruption inside the refuge. The collision in
the immediate-entry control demonstrates why the same logic cannot be
assumed to work from a stopped pose in the opposing lane.

## CARLA

The original bus measured 8 by 2.2 m in BasicSim. The CARLA 0.9.16
Fuso bounding box measured 10.27 by 3.94 m. The first staged path did
not leave enough clearance for a braking footprint. It finished only
three of seven cases. A separate path increased the offset from 4.20
to 4.35 m and extended the first lane change by one metre. The limits
on speed, road area and clearance stayed fixed. The wider path repeated
all seven scheduled outcomes in BasicSim to the displayed precision
before the two monitoring changes below. In BasicSim the timing check
reduced the late acceleration time from 69.30 to 68.80 s. Checking
the actual overlap reduced it further to 67.30 s. The other six times
and all seven forced-wait telemetry traces were unchanged. Four of the seven requests actually started a pass.
The other three continued in the original lane once the bus moved.

The car used CARLA physics on a generated OpenDRIVE test surface.
Other actors followed kinematic scripts. The planner received simulator
state. Each run used a separate reset. These are development cases and
the path was adjusted after inspecting them. There is no held-out map,
camera or LiDAR validation in this comparison.

The wider path alone completed six cases. In the last case a receding
vehicle disappeared from observation after clearing the entire path.
Cancelling on this event cost the remaining time. Retiring that track
after a geometric check let the car reach 68.2 m. At that point an
emergency stop followed by a five-second hold would have put it in
the way of the departing bus. A separate attempt to extend the approach
to 12 m failed with `entry_requires_refuge`.

The timing check keeps the 10 m approach. It checks the earliest
arrival at each swept section and allows for the opposing car to brake
at up to 4 m/s² along its current heading. In a separate diagnostic run,
the pass started at 44.55 s instead of 45.30 s. The car reached the
destination at 71.80 s from the start. These three diagnostic runs
are excluded from the table. All columns measure seconds after the
decision at 1 s.

In the full series, the same timing check started the pass at 44.80 s
and timed out. At 67.55 s the car was still completing the pass at
69.69 m. In the single successful run it was already following the
original lane at 70.41 m. Both runs are retained.

At a bend the point nearest the oncoming vehicle along its direction
of travel can lie outside its swept width. The final check intersects
the buffered hull with the full opposing strip before testing whether
the rear bumper has cleared the crossing. A separate calculation built
reachable polygons directly in road coordinates across 768 combinations
of pose, speed and heading. All 322 overlaps and 446 clear cases agreed.
This checks the geometry under the same assumptions. These samples
are separate from simulated drives.

| CARLA case | Previous | First staged path | Wider staged path | Timing bound | Final |
| --- | ---: | ---: | ---: | ---: | ---: |
| `long-stop` | 37.75 | T | 52.30 | 52.55 | 52.30 |
| `slow-opponent` | 37.75 | T | 53.05 | 53.30 | 53.30 |
| `short-stop` | 61.55 | 43.80 | 43.80 | 43.80 | 43.80 |
| `departure-mid-pass` | 57.65 | 51.80 | 51.80 | 52.05 | 52.05 |
| `small-gap` | 61.00 | 58.05 | 58.05 | 57.80 | 57.80 |
| `late-crossing` | T | T | 52.45 | 52.20 | 52.45 |
| `late-acceleration` | T | T | T | T | 69.55 |

The final series finished all seven cases on time. On early departure
it saved 17.75 s relative to the previous policy. It took an extra
14.55 s on a long stop and 15.55 s against a slower opponent. Neither
the timer alone nor the geometry alone explains the overall result.
The ego speed cap was 3 m/s throughout.

Two additional resets repeated the late acceleration case. All three
drives began the pass at 43.30 s and arrived at 70.55 s from startup.
Both repeats are excluded from the count of seven scenarios. The full
plugin suite passed 872 tests. A separate subset of 172 tests passed
against the stock AVLite core.
