# Bypassing a stationary bus

13 December 2026. Local checkout of `research/diffusion-planning` based on
`81cbb0f`, AVLite core based on `d631c09`. Runs used uncommitted plugin
changes. The manifests record hashes of the source files. See the
[configuration and launch commands](../rule-behavior.md#a-conditional-forward-exit-after-a-long-stop).

## The missed deadline

The bus stood at x = 32 m and left at 65 s. The approaching vehicle started
245 m away at 3 m/s. The mission allowed 80 s to reach the 80 m destination.
Three BasicSim runs shared the same checkpoint at 1 s, with an identical
repeat for each. Waiting left the car at 39.11 m at the cutoff. Driving up
to the bus and stopping at 21.50 m left it at 58.94 m. The conditional
bypass started at 8.10 s and reached the destination at 40.75 s. The approach
was an additional experimental control on this straight road.

## BasicSim

The table shows elapsed seconds from the decision at 1 s. The five-second
post-arrival contact check is excluded from elapsed time. Both policies run
through AVLite. The strict policy declined every bypass in these seven cases,
so it matched waiting. Each entry has two identical runs. The intervention
requests a bypass subject to the guard and can still end up waiting.

| Case | Wait | Conditional bypass request |
| --- | ---: | ---: |
| Long stop | Timeout | 39.75 |
| Slower opposing vehicle | Timeout | 39.75 |
| Bus departs at 16 s | 44.25 | 56.30 |
| Bus departs at 24 s | 52.25 | 52.65 |
| Small gap | 58.25 | 58.25 |
| Late pedestrian with long stop | Timeout | Timeout |
| Late acceleration with long stop | Timeout | Timeout |

For bypass requests, completion improved from 3/7 to 5/7. The vehicle center
crossed y = 2.1 m in five cases. Only the first two completed the full bypass
and continued on the original lane without a stack replacement. No final run
had a contact or boundary violation. The original transition and dynamic
grids retained 40/40 and 16/16 successful condition–decision pairs. Across
the three grids the final version ran 35 cases × 2 decisions × 2 repeats.

An earlier version collided at 44.30 s when the oncoming car accelerated
after departure. Checking for changed tracks while still inside the refuge
stopped the car at 3.89 m. Its second attempt came too late. A pedestrian
appearing at 12 s also caused a missed deadline when the bus stayed until 65 s.
The eight-second observation window and the velocity allowance are experimental
parameters. Five cases share identical initial observations but different
future events. The controller has no access to the event script or cutoff.

## CARLA 0.9.16

Each version used sequential resets, a flat OpenDRIVE surface, physics for
the ego car, scripted kinematic actors and simulator observations. Geometric
overlaps and collision sensor events count as contacts. Each run here uses a
bypass request. The first comparison preceded the departure monitor.

| Case | Strict admission | Conditional entry before monitor |
| --- | ---: | ---: |
| Long stop | Timeout | 37.75 s |
| Slower opposing vehicle | Timeout | 37.75 s |
| Acceleration at 7 s | 46.05 s | 45.80 s |
| Braking at 13 s | 45.80 s | 46.05 s |
| Crossing at 7 s, 0.8 m/s | 45.95 s | 45.95 s |
| Crossing at 12 s, 1.6 m/s | 45.95 s | 67.70 s |

Times start at the decision, 1 s into the long stops and 1.5 s into the
other four cases. The slow response to the later crossing is a regression.

A separate confirmation with the departure monitor completed both long
stops in 37.75 s from the decision and the 12 s crossing in 67.95 s.
The long stop combined with either a late pedestrian or late acceleration
timed out. None of these five trials had a contact or boundary violation.

The controller assumes a stationary blocker and limited opposing speed
growth. It cannot guarantee these conditions or a successful recovery from
an exposed stop. The cases were used during development. They do not
establish generalization, an advantage from learning or real-road safety.
