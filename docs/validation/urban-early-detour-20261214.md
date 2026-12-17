# Town10HD • Shared entrance closure

The original [junction tests](urban-detour-20261214.md) start inside a turn.
Both available exits pass through the same obstruction. To test an earlier
decision, the upstream fixture starts the Audi A2 on the preceding lane.
The destination, obstacle coordinates, background spawns and acceptance
criteria stay fixed. The upstream time budget is 180 s instead of 90 s.
The two starting positions answer different questions.

## Results

CARLA 0.9.16, AVLite road rules, 100 ms steps, seed 417, ten background
cars and a requested speed of 10 m/s. Times are simulated seconds.
Free traffic allows Traffic Manager to change lanes and pick its own route.

| Obstacle | Traffic | Time to blocked status after the fork | Time to finish from upstream | Minimum upstream clearance |
| --- | --- | ---: | ---: | ---: |
| Bus | Routed | 15.6 s | 141.8 s | 1.71 m |
| Queue | Routed | 16.1 s | 152.1 s | 1.69 m |
| Bus | Free | 15.6 s | 150.8 s | 1.71 m |
| Queue | Free | 16.1 s | 158.5 s | 1.61 m |

The four upstream switches occurred at 6.7 s with 4.16 m between the
front bumper and the fork. The first frame on the new route was at 6.8 s.
All four vehicles reached the original goal via a 465 m route. They bypassed
STOP 947, so these four trips provide no evidence about STOP compliance.
The four original missions remain failures even though they now end with a
specific reason. The 180 s budget matters. None of the longer trips would
have finished in 90 s.

The separate `--clear-branch` controls passed in 101.4 s (bus) and 100.2 s
(queue). They move the obstruction 10 m farther and change the traffic spawn
area. Both used the shorter 325 m diversion.

## Development failures

Two pilot runs stopped when Traffic Manager removed a queued car after
roughly 93 s. Long scenarios now retain the same physical cars by braking
stationary vehicles briefly and restoring their driving policy. This can
change background trajectories. The adapter still aborts on any lost actor.

One development run in free traffic recorded a collision 30.4 s into the
queue scenario. A neighbouring car moved into the ego lane. On the repeat,
the closing-speed limit reduced ego speed at 29.8 s from 7.83 to 4.00 m/s.
The centres of the two cars were 9.74 m apart at that point, up from 3.92 m.
The repeat passed. This is one regression example on the development seed.

## Reproduction and scope

Follow the [Town10 instructions](../urban-town.md#divert-before-entering-the-blocked-approach).
Run the bus and queue cases with and without `--upstream` and repeat both
with `--free-traffic`. Give every batch a new directory. A batch containing
a blocked mission returns 1. Check `carla_verified`, `sources_unchanged`
and each `run/result.json` before interpreting the exit code.

The planner receives delayed actor states from CARLA. The 65 m range
filter does not check line of sight. A bus behind buildings might be
invisible to onboard sensors at this decision point. The experiment tests
a map-based alternative with a rule-based monitor on one junction.
