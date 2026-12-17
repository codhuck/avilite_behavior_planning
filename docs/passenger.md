# Passenger missions

Run these examples from the plugin directory with AVLite and the plugin dependencies installed. This is a simulation experiment on a surveyed campus. The existing mission profiles keep their current planners.

## Try a trip

```bash
python tools/check_passenger.py --interactive
```

The default request is to drop the passenger at the main entrance by 09:02 and park afterwards. The simulation starts at 09:00. Four seconds into the trip a vehicle blocks that entrance. Type `второй вход` or `третий вход` within ten simulated seconds of the question. Type `жди` to keep the original destination. If the entrance stays blocked, the planner records an assistance request and holds. The console does not contact an operator.

Ask `Какие есть варианты?`, `Почему остановились?` or `Почему нельзя объехать?` during the trip. Answers refer to a recorded decision time. Use `Стой` to cancel. Closing the input stream also requests a stop. In the parking example, try `Стой, лучше припаркуйся напротив` after the initial space is selected.

```bash
python tools/check_passenger.py --parking perpendicular_forward --interactive
python tools/check_passenger.py --delay 5 --reply "третий вход" --output trip.json
python tools/check_passenger.py --parking parallel --change 0.6 --output parking.json
```

Without `--interactive` the fixture submits the specified reply automatically (default `второй вход`, two seconds). A change fraction refers to travelled path length. Values supported by the fixture are `parallel`, `perpendicular_forward` and `perpendicular_reverse`. The console accepts controlled Russian phrases. The experimental character trigram model is evaluated separately. It can suggest a clarification but cannot approve a destination.

## Execution

For older fixtures, [adapt_contract](../missions/legacy_ride.py) translates a MissionContract using explicit stop and bay mappings. It restricts the survey to the allowed destinations and carries over the parking deadline.

- [Trip and Journal](../missions/passenger.py) store map keys, separate deadlines, permissions and a revision. The command interface checks message IDs, offer IDs and the revision. The structured entry point is `PassengerPlanner.start(Trip(...))`.
- [PassengerPlanner](../execution/passenger.py) runs as an opt-in local planner. The [campus fixture](../scenarios/passenger_campus.py) builds a PlanningSyncExecuter with PlanningBasicSim, the planner and ParkingController. The planner passes a LocalPlan with path, velocity and parking metadata to the controller. The text interface has no controller access.
- [Route preparation](../planning/passenger_routes.py) builds static route geometry in a worker. All exits lead to one parking approach. The planner checks a candidate manoeuvre from that approach, then recomputes it from the measured pose. The reply window uses a braking reserve and estimated remaining time. It is a heuristic for this geometry. Traffic behind the vehicle is represented by a flag.
- Changing parking side first requests a stop. After acknowledgement the planner checks a reversed prefix of the travelled geometry from the current pose against fresh obstacles and the drivable area. A blocked return triggers assistance. The controller generates new commands throughout. A second change during return can retain the return manoeuvre.
- Each journal entry has a chained checksum. `Journal.replay(events)` checks ordering and reconstructs the last contract. To replay motion, run the same fixture parameters and compare the saved pose traces. The checksum alone cannot authenticate a log or reconstruct raw sensor frames.

## Repeat the study

```bash
python tools/study_passenger.py study
python tools/audit_rides.py study
python tools/ride_ablations.py study controls
```

For three workers, launch the first command three times with distinct `--shard 0`, `--shard 1` and `--shard 2`, always adding `--total 3`. Wait for all workers before auditing. Use a fresh directory after code or scenario changes. Each run saves a compressed trace with decision events. The audit outputs `rides.csv`, `intent.csv` and `audit.json`.

The four modes are a fixed request without dialogue, a stopped wait, forward progress with replanning, and speed control to keep the alternatives reachable. Both response choices are driven separately. The audit checks that the pre-response poses match and that each requested destination was actually reached. The background fixture waits for the initial job before simulation time starts. The experiment measures motion under a fixed simulation clock and does not measure real-time scheduling gains.

## CARLA

Use a disposable local CARLA 0.9.16 server. **Each command replaces the server world** with a flat OpenDRIVE pad. These tools require the CARLA Python API and OpenCV. Start a dedicated server on the matching port first.

```bash
python tools/passenger_pad.py --exclusive-port 2290 --suite gaps
python tools/passenger_pad.py --exclusive-port 2290 --campus campus
```

The gap suite uses a level camera and LiDAR on the ego vehicle. It estimates a gap between observed neighbours in a known straight strip, requires ground returns and uses RGB to identify a light neutral neighbour. The nominal centre is used for scoring. Ego pose, the sensor transform and vehicle dimensions come from the simulator. A missing detection is not proof that the whole area is occupied.

The campus run has scripted traffic, a crossing pedestrian, a closed entrance, a temporary obstruction and a surveyed bay. It supplies scene facts to the planner directly. Both runs step CARLA and call the plugin planner and AVLite controller from the test harness. They do not exercise the ROS executor or a real vehicle. [Painted spaces](../parking/painted_bays.py) use a separate flat-ground calibration and have synthetic coverage only.

## Passenger replies at a city junction

The reply deadline applies when the planner receives a selection. If the car
is yielding or observations are stale, it holds the selection until it can
check the route again. A closed entrance still invalidates the choice. The
REPLY event records the receipt time and the end of the offer window.

[drive_city.py](../tools/drive_city.py) exercises that decision layer on
Town12 and Town13. It expects a dedicated synchronous CARLA 0.9.15 server on
port 2450, a 50 ms step, a readiness log and route files from
[build_city_routes.py](../tools/build_city_routes.py). It uses simulator
positions and a separate tracking controller. The run ends at drop-off.

The controller checks the car footprint against other vehicles along the
turn. It also projects nearby traffic at constant velocity for up to two
seconds. The crossing check includes pedestrians approaching the lane.
For a successful drop-off the car must stop at the selected entrance and
stay there for one second within the 78-second budget.

The estimated time to arrival includes the turn, a queue allowance and the
local signal timer. A DEADLINE_RISK event records a forecast over budget.
The signal timer alone can underestimate the wait at a grouped junction.
For experiments, `--observe-signals` observes local traffic lights for up
to 200 simulated seconds before traffic spawns. It predicts the next green
after two consistent cycles and falls back to the timer if the prediction
expires. This requires simulator signal access and changes the initial
phase of the run. It never authorizes crossing on red.

### A queue beyond the stop line

The driver checks the vehicle footprint along each turn and the first car
length beyond the junction. A slow vehicle (under 1 m/s) in that corridor
limits the approach speed immediately. After 1.5 s of obstruction, the
planner can ask about a different entrance. A clear interval of 0.45 s
releases the hold. A gap over 0.3 s resets the observation history.

Supply `Scene.occupied_exits` with the entrance IDs currently obstructed
and `Scene.blocked_exits` with the persistent subset. Leave the first
field at `None` when the observation is missing. An empty tuple reports
a clear road. The city adapter uses the common route up to sample 145.
The last opportunity to switch is 3.5 samples before that point because
steering at rest targets a point three samples ahead.

A change requires a current offer and passenger confirmation unless the
trip already permits alternatives. The planner checks the route again
after a yield or an observation gap. If the original turn clears before
the passenger answers, the offer expires and the car resumes its trip.
A refusal keeps the agreed destination. Silence follows the trip policy.
The ordinary city cases provide no automatic reply to these extra offers.

To exercise the three responses, run this separately after the main
series. Use the same root directory as the city driver and a new output
directory name for each run.

```bash
python tools/drive_city.py Town12 "$root" queue12 --exit-queue
python tools/drive_city.py Town13 "$root" consent13 --cases left --diversion-reply accept
```

The queue suite places a car at the third exit and removes it at 38 s.
The scripted passenger accepts a change, refuses it or stays silent.
Check the NEGOTIATE, REPLY and COMMIT events in the saved trace.
The second command adds a scripted reply to a naturally occurring queue.
Whether a queue develops depends on the traffic. Report these runs separately
from fixed-destination scores.

## Drop-off before the junction

The city driver can offer a shorter trip when the remaining exits are
blocked or the predicted signal wait puts the deadline at risk. A passenger
who accepts must walk the remaining distance. Count this outcome separately
from arrival at the requested entrance.

The following commands use the same dedicated server and route directory
as the city cases above. Each output directory must be new.

```bash
python tools/drive_city.py Town12 "$root" blocked --near-stop --blocked-approach
python tools/drive_city.py Town12 "$root" original --align-green --cases lost
python tools/drive_city.py Town12 "$root" straight --align-green --release-on-straight --cases lost
python tools/drive_city.py Town12 "$root" shorter --align-green --near-stop --diversion-reply accept --cases lost
```

`--align-green` observes two complete cycles, then waits for the approach
light to turn green before spawning traffic. The trip clock starts 20 ticks
later. No signal is forced. This matches the initial phase. Other actors
can still move differently. `--release-on-straight` ends the turn speed cap
once the rear is outside the junction and the car is aligned on a clear
straight section. Speed limits, obstacle checks and the stop dwell still apply.

`--near-stop` uses simulator actor positions out to 100 m instead of 62 m.
It checks up to seven places in a mapped parking lane on the right, starting
closest to the junction and moving back in 3 m increments. The route stays fixed
once offered. Checks include a smooth entry, parked vehicles,
moving objects and pedestrians. For this experiment the scenario author allows
drop-off in that lane. A parking lane alone does not establish permission to
stop on a public road. A signal-based offer also requires signal observations.
An adapter supplies a fresh `Scene.near_stop` with the destination key, last
switch position, estimated travel time and reason. The route must already
exist in the adapter. Withdrawal removes the option. A reply is checked
again after yielding. Neither silence nor permission to substitute entrances
authorises an early drop-off. Trips with a subsequent parking task are excluded.

To reproduce an occupied parking lane on Town13, run the following with
the Town13 server and route files. Use separate output directories for
different vehicle counts.

```bash
for count in 0 1 2 3 4; do
    python tools/drive_city.py Town13 "$root" "parked$count" --cases lost \
        --near-stop --parked-cars "$count" --align-green --diversion-reply accept
done
```

The test places up to four cars 6 m apart and records their measured
positions after they settle. With four cars the entire test strip should
be unavailable. Check `bay_checks` in `result.json` for the initial survey.
Add `--park-after-survey` with a nonzero car count to put the vehicles
in place between path selection and departure. They are already stationary
when the trip starts. The driver can observe them on approach.
If traffic blocks the selected path before an offer, the driver checks
which other entries are still reachable. The trace records these changes
in `bay_changes` and the approach clearance in `bay_samples`. A blocked
path during an open offer requires withdrawal before another can be offered.

The blocked suite stages a stopped vehicle on the remaining branch and
scripts acceptance, refusal and silence. Check `trace.json.gz` for the offer,
reply and final contract. A stopped vehicle that cannot reach any available
entrance even at the optimistic travel time requests help before the deadline.
This request ends the run without a successful drop-off.

### Interrupting a pull-in

After accepting the early stop, the passenger can say
`Вернись в полосу, едем к прежнему входу` while the car is pulling in.
The request must refer to the current trip version. A plain `Стой` stops
the car without requesting a return.

The planner stops first. The city adapter builds a forward path from the
measured pose to the original lane on a straight section before the crossing.
It checks the remaining path and approaching traffic from behind on each tick.
Only after the whole car is back in the lane with at least 10 cm to either
edge and a heading error of at most 5 degrees does it restore the previous
entrance. A missing adapter, unavailable path or return timeout produces a
request for assistance. A pedestrian or a temporarily occupied bay triggers
a wait. Once clear, the car continues towards the agreed stop.

On a dedicated Town13 server, using the route files described above, run

```bash
python tools/drive_city.py Town13 "$root" returns --interruptions --release-on-straight
python tools/audit_interruptions.py "$root/returns"
```

The four events are a changed request, the same request with a blocked
return lane, a vehicle obstructing the bay or its exit, and a pedestrian
crossing the path. Each occurs at 10, 30, 60 and 90 percent of the 15 m
entry segment by distance along the road. The staged vehicles are removed
after five seconds. The crossing pedestrian walks for up to seven seconds.
The adapter reads simulator actor states. The experiment assumes a continuous
parking strip beside the driving lane. It covers a forward pull-in only.

The audit replays the trip journal and checks measured poses, speeds and
commands in the trace. Read `audit.csv` for the return time, lane clearance
and final outcome. A verified return can still miss the 78 s trip deadline.
An assistance request counts as an incomplete trip. Use `--partial` only
to inspect an ongoing batch.

### Returning to moving traffic

On the same Town13 setup, run the following in a new output directory.

```bash
python tools/drive_city.py Town13 "$root" traffic --moving-gaps --release-on-straight
python tools/audit_interruptions.py "$root/traffic"
```

The passenger cancels at 90% of the pull-in. Earlier in the manoeuvre the
driver stages a group of cars behind the passenger vehicle. Each runs the
background controller, which can slow for other vehicles and signals.
The five cases vary their initial spacing and requested speed. The planner
sees observed boxes and velocities. Only the scenario driver reads the
initial offsets and speed settings.

Before pulling out, [the admission check](../planning/merge_gap.py) projects
the observed vehicles onto the lane. It reserves room for a stationary
leader and tests whether a following vehicle could close the gap before
the return is complete. The estimate allows 1.4 s for launch and assumes
67% of the lower of the speed limit and the 2 m/s return cap. It reserves
2 m behind the leader and 2 m plus 0.8 s of the follower's travel at the
rear. These are experimental settings for the Town13 controller.

The gap and the path checks must agree for 0.35 s in moving traffic.
An interruption in observations resets confirmation. A falling rear margin
that would be exhausted during launch also resets it. This test subtracts
the rate of closure already expected from the observed speed. After departure
the controller keeps checking the path and approaching traffic.
If the wait reaches its 24 s limit, the planner requests assistance. Departure
starts a separate 24 s manoeuvre timeout. The original trip deadline stays
in force. During a merge into moving traffic the controller caps the
command at 2.5 m/s. Admission retains the more conservative 2 m/s estimate.

Inspect `gap_checks` and `flow_samples` in each trace. The former records
time, reason, front and rear margins in metres, forecast duration in
seconds, the original clearance check and the final admission flag.
Negative margins mean that the available distance falls short of the
reserve. The audit counts passing vehicles from their positions and
checks the stop, release, lane alignment and drop-off. In the `short`
case it checks that the car stayed stopped and requested assistance.
This remains an incomplete trip in the summary.

### Testing a faster return from rest

Run the same five traffic patterns and two controls with the optional
launch model. Keep each run in a separate directory.

```bash
python tools/drive_city.py Town13 "$root" launch --moving-gaps --release-on-straight --rolling
python tools/audit_interruptions.py "$root/launch"
```

The simulated car stops before deciding. It can now consider leaving ahead
of the first car. The pilot assumes a 0.35 s response delay and 2 m/s²
acceleration up to 3.4 m/s along the road. The command is capped at 4.2 m/s.
The planner projects each following vehicle at its observed speed plus
0.5 m/s and checks the closest approach during acceleration and at completion.
It also reserves space to brake if the leader stops. The controller checks
the swept path and updates the forecast every tick. A hold resets the delay.
These assumptions are specific to the simulated Audi on this road.

If a queue forms ahead while the car is waiting, the planner switches to
the slower return (at most 2.5 m/s). A change of profile clears the previous
gap confirmation. The car keeps the selected profile until it is aligned
with the lane. The controller can still stop for a blocked path.

In the launch experiment, the original five cases test whether the vehicle
can leave ahead of the stream. In a queue it may instead let traffic pass
and take the slower return. Both outcomes require a completed drop-off
by 78 s. The extra `queued` case requires one car
to pass first. In `convoy` the first car starts closer and the column leaves
no usable opening. A stopped request for assistance is expected there.
The baseline still requires the original passing order and a hold in `short`.
Compare the two sets of outcomes separately.

Both policies use the route geometry after the vehicle has rejoined the lane.
The controller slows ahead of bends and obeys the current speed limit.
The arrival estimate uses this limit. The optimistic bound for rejecting a
destination allows for speed signs changing on the next road, up to the trip
speed ceiling. The 78 s deadline includes one continuous second at rest.

The trace records moving checks in `in_motion` and the obstacle limiting
speed in `constraint_samples` (time, actor ID if available, current or
predicted overlap, box and velocity). The audit measures the gap from the
recorded vehicle positions. It subtracts both body radii, 2 m and 0.8 s of
rear travel. It also checks the four corners of the passenger car against
the mapped lane after re-entry. The final tangent extends past the stop to
measure the front corners. All observations use CARLA actor states.

For a repeat, use a fresh output directory and append `--cases medium`
to the driver command. Run the audit with `--partial` on that directory.
Keep the original result. The same seed can produce different gaps as the
background cars react to the pull-in. Compare the first `gap_checks` entry
and the corresponding `flow_samples` before attributing a change to policy.

## Timing check

```bash
python tools/ride_budget.py clock
```

This extra benchmark tests South Gate and Library, two further campus layouts with six scripted vehicles. One step includes dispatch, planning, control, simulation and footprint checks. Each step is timed using the host clock. The strict score rejects a run if any step took over 50 ms. The simulator still records the resulting trajectory. This measures overruns without modelling delayed actuation. The checker compares the traffic geometry at matching simulation ticks and records every step duration.
