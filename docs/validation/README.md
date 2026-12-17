# Validation reports

- [Mission suffix planning — 5 December 2026](mission-suffix-20261205.md)

Each report records its source, environment, checks and limitations. Results
from different dates or backends should not be combined into one test count.

For commands to run today, see [testing](../testing.md).

## Reports

- [Longitudinal control with matched pedestrian and vehicle tracks](urban-controller-20261214.md)

- [Pedestrians on a diversion — 14 December 2026](urban-crossing-20261214.md) compares three walking patterns under two traffic seeds.

- [Shared entrance closure — 14 December 2026](urban-early-detour-20261214.md) compares starting before and after the last usable fork in Town10.

- [Forecasting the return to the original lane — 14 December 2026](merge-forecast-20261214.md) compares three policies and independent bypass timings in Town10.

- [Town10 urban control runs and paired road selection — 14 December 2026](behavior-town10-20261214.md) tests transfer to a new corridor and measures the cost of waiting for an alternative.

- [Learning the road choice at a fork — 14 December 2026](behavior-selector-20261214.md) compares a fitted time model with rules in paired CARLA trials.

- [Background preparation at a fork — 14 December 2026](behavior-async-20261214.md) measures worker latency, selection time and fresh obstacle vetoes in CARLA.

- [Time to stop and outcomes at a fork — 14 December 2026](behavior-outcomes-20261214.md) compares forecasts with paired CARLA drives and measured standstill.

- [City lane changes and pedestrians — 14 December 2026](behavior-city-20261214.md) covers two CARLA towns, LiDAR delays and outages, and closures at cruising speed.

- [Detour completion without a mission deadline — 13 December 2026](behavior-progress-20261213.md) covers long waits, reopening and progress diagnostics.

- [Recovering a lead after a LiDAR outage — 13 December 2026](behavior-lead-link-20261213.md) checks whether a new track can take over the yield obligation after a blocked turn.

- [A blocked detour after the turn — 13 December 2026](behavior-return-20261213.md) compares waiting with a stopped return to the original road.

- [Choosing a road before a queue — 13 December 2026](behavior-fork-20261213.md) compares route choice, deadline warnings and simulated preparation time.

- [Earlier turn on the surveyed bend — 13 December 2026](behavior-shortcut-20261213.md) compares two routes with the same endpoint and speed cap.

- [Crossing a tangent and releasing a lead vehicle — 13 December 2026](behavior-divergence-20261213.md) checks end-on LiDAR measurements and route separation.

- [Late returns and the 24-second target — 13 December 2026](behavior-reserve-20261213.md) compares approach speeds and checks whether an earlier start can meet the deadline.

- [Speed regulation and split bus returns — 13 December 2026](behavior-stability-20261213.md) checks repeated slowing and distinguishes bus fragments from separate traffic.

- [Following and track recovery — 13 December 2026](behavior-recovery-20261213.md) measures departure delay, speed changes and identity after a bus blocks the view.

- [Tracking through an occlusion — 13 December 2026](behavior-multitrack-20261213.md) compares a road patch with multi-vehicle LiDAR tracking.

- [Resuming after a lost crossing observation — 13 December 2026](behavior-sensors-20261213.md) checks synchronized CARLA RGB and LiDAR measurements.

- [A late pull-out and a missing neighbour — 13 December 2026](behavior-occlusion-20261213.md) compares speeds, track loss and ambiguous returns.

- [Observing a pull-out on approach — 13 December 2026](behavior-yield-20261213.md) covers rolling observations, the clearance margin and track ID changes.

- [Yielding to a possible pull-out — 13 December 2026](behavior-departure-20261213.md) compares stationary and moving neighbours on mirrored S-bends.

- [Reviewing corrections — 13 December 2026](behavior-gate-20261213.md) compares a braking and clearance veto with keeping the current path, refresh and restart.


- [Repeated corrections on turns and bypasses — 13 December 2026](behavior-curves-20261213.md) compares timer and progress triggers in BasicSim.

- [Closed-loop crossings — 13 December 2026](behavior-loop-20261213.md) compares hold release and moving path corrections in BasicSim.

- [Choosing when to switch — 13 December 2026](behavior-switch-20261213.md) covers cancellation delays, pedestrian acceleration and diffusion updates during motion.

- [Choosing a maneuver while moving — 13 December 2026](behavior-motion-20261213.md) covers bypass, yielding, track delay and local diffusion proposals.

- [Choosing when to leave a bay — 13 December 2026](behavior-transfer-20261213.md) compares three fitted selectors and checks departures with missing or delayed tracks.

- [Deadlines and staged departure — 13 December 2026](behavior-deadline-20261213.md) covers two missed deadlines, an early departure and interrupted passes.

- [Bypassing a stationary bus — 13 December 2026](behavior-gap-20261213.md) compares waiting, moving closer and passing on a surveyed route.

- [Bypass admission and the cost of waiting — 13 December 2026](behavior-admission-20261213.md)
  covers two reproduced CARLA contacts and a missed opportunity during a long bus stop.

- [Cancellation speed and changing traffic — 13 December 2026](behavior-dynamics-20261213.md):
  fewer moving interruptions on the regression grid; additional acceleration and
  pedestrian cases, with unresolved failures and no observed CARLA improvement.

- [Plan-and-Patch comparison — 7 December 2026](plan-patch-20261207.md):
  432 paired search calls, 84 native trials and a prepared 8B model pilot;
  original paper results have not been reproduced.

- [Behavior-plan repair — 7 December 2026](plan-repair-20261207.md):
  masked diffusion, compiler feedback and native closed-loop execution;
  98 BasicSim trials, 42 physical CARLA trials and retained failures.

- [Town10 control and scenario follow-up](urban-development-20261206.md):
  launch control, pedestrian waiting, contact diagnostics and blockage signals;
  six CARLA runs and 69 automated tests.

- [Town10 urban scenes in CARLA](urban-carla-20261206.md): six physical fixtures,
  seven recorded runs including a diagnostic repeat; failures retained.

- [Moving maneuver handover — 5 December 2026](moving-handover-20261205.md)

- [Dynamic parking traffic in CARLA — 5 December 2026](dynamic-traffic-20261205.md)

- [Censored execution-time forecasts in CARLA — 5 December 2026](execution-survival-20261205.md)

- [Paired computation/motion benchmark — 5 December 2026](compute-benchmark-20261205.md)
- [Frozen task selectors in CARLA — 5 December 2026](diffusion-carla-20261205.md)

- [Refined categorical diffusion — 5 December 2026](diffusion-refinement-20261205.md)
- [Fresh completion cohort and ensemble — 5 December 2026](completion-generalization-20261205.md)
- [Completion-guided diffusion — 5 December 2026](temporal-diffusion-20261205.md)
- [Diffusion behavior selection — 5 December 2026](diffusion-behavior-20261205.md)
- [Motion/computation scheduling — 5 December 2026](compute-motion-20261205.md)
- [Repository maintenance and release checks](repository-20261201.md)
- [Multi-LiDAR parking validation](sensor-parking-validation.md)
- [Scenario runner checks, 26 November 2026](scenarios-20261126.md)
- [Scenario lab checks, 29 November 2026](scenario-lab-20261129.md)
- [Проверка HD-map поведения](road-and-race.md)
- [Regulatory scenarios, 29 November 2026](regulatory-scenarios-20261129.md)
- [Physical mission recovery — 30 November 2026](physical-missions-20261130.md)
- [Sensor perception validation](perception.md)
- [Parking validation with new geometry, pedestrians and LiDAR noise](parking-robustness-validation.md)
- [Observation contract checks, 25 November 2026](observation-contract-20261125.md)
- [Mission validation — 23 November 2026](missions.md)
- [Planning-plugin follow-up, 24 November 2026](meeting-20261124.md)
- [Planning-plugin follow-up, 1 December 2026](majid-followup-20261201.md)
- [Majid feedback audit, 29 November 2026](majid-audit-20261129.md)
- [Main-branch follow-up, 25 November 2026](main-20261125.md)
- [Core API review checks — 26 November 2026](core-review-20261126.md)
- [Coordinator follow-up — 19 November 2026](coordination-carla-validation.md)
- [Adaptive mission checks — 30 November 2026](adaptive-missions-20261130.md)
- [Original community-plugin packaging checks](packaging-20261120.md)

- [Moving high-speed stress tests](moving-stress-20261205.md): physical CARLA and kinematic comparison, including retained failures.
