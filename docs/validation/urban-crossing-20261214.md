# Town10HD • Pedestrians on a diversion

Can the upstream decision survive changes in the traffic and a pedestrian
crossing after the handover? The [initial test](urban-early-detour-20261214.md)
used one traffic seed without pedestrians. This run keeps that junction,
the goal and the 465 m diversion. It tests free traffic in CARLA 0.9.16
with two new seeds, 821 and 934. Each scene has ten moving traffic actors,
a bus or a queue blocking the original entrance, and three pedestrians.

## Design

Use the [matched pedestrian trial commands](../urban-town.md#matched-pedestrian-trials-on-the-upstream-route).
Each case and seed supplies one group of three trials. Start the clock
when the centre of the ego vehicle comes within 20 m of crosswalk 1139.
The same walkers stay at the curb, step out together or start two seconds
apart. Keep AVLite's road rules, the ego controller, the 10 m/s cruise
setting, the 100 ms step and the 180 s mission budget fixed across conditions.
The planner uses delayed actor states. The pedestrian trigger is part of the
simulator fixture.

Measure entry at the first recorded intersection between the ego footprint
and the crossing polygon. Compare elapsed time from trigger to entry within
each group. Count stopped samples at or below 0.1 m/s before entry. Check
that each pedestrian actually traverses the polygon. Compare all positions
until the trigger and inspect contacts and violations throughout the trip.
The paired difference includes the responses of other road users.

## Results on the corrected adapter

All 12 trips met the original acceptance criteria. All 24 pedestrian
traversals finished. No collision sensor events or simultaneous ego and
pedestrian occupancy of the crossing were recorded. The smallest sampled
gap to a walker was 3.59 m. Each run switched to the upstream route at 6.7 s.

| Traffic seed | Obstacle | Curb (s) | Together (s) | Staggered (s) |
| --- | --- | ---: | ---: | ---: |
| 821 | Bus | 7.9 | 20.5 | 24.1 |
| 821 | Queue | 8.0 | 20.5 | 24.2 |
| 934 | Bus | 7.7 | 20.5 | 24.2 |
| 934 | Queue | 7.7 | 20.5 | 24.1 |

Times run from trigger to crossing entry. Within each row, all actors'
positions matched to 0.1 mm up to the trigger. The car never stopped at the
empty crossing. With walkers it stopped for 9.5–10.5 s for a group and
13.3–14.1 s for staggered starts. The first ego sample on the crossing
followed the last occupied sample by 3.6 s in all eight runs. This interval
includes moving up to the crossing after the stop.

## Development record

The pilot on seed 417 reached the destination but accumulated 35.5 s stopped.
The 35 s limit stayed in force. During the first staggered trial with the bus
on seed 821, background car `traffic_4` struck `walker_1` at 76.2 s. The
simulator subsequently removed the pedestrian. The run was invalidated.
The adapter now sends synchronous brake commands on every held tick and
continues yielding to an occupied crossing ahead even if the car has stopped.
At 76.2 s the same vehicle was stationary in the repeat. Both fixes were
applied together, so their individual effects are unknown.

The pilot and all three pre-fix attempts are outside the final matrix.
The full matrix uses one corrected version. Seed 821 is a regression check.
Seed 934 was first run after the change. Both seeds exercise the same
geometry. The cases sharing a seed are related. No statistical claim about
general urban performance follows from this small set.
