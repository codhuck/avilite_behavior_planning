# Think in Motion: implementation status

The research question is how a vehicle selects a task, computation budget and
approach motion before the opportunity to execute a maneuver expires. The short
research plan covers urban driving, racing and later PIX Robo-EV trials. This
page separates working components from experiments still needed.

| Component | Current evidence | Remaining work |
| --- | --- | --- |
| Diffusion task/effort selection | [Parking selector](../diffusion-behavior.md) and [paired runs](../compute-benchmark.md) | Domain-specific urban/racing observations and action data; no blind reuse of the parking checkpoint |
| Search while moving | [Owned parking worker](../compute-motion.md) | Calibrate natural workloads for larger urban/racing solvers |
| Plan acceptance on the move | [Timed moving contracts](../moving-handover.md) with native AVLite corridor trials and [CARLA stress failures](../validation/moving-stress-20261205.md) | Traffic-aware continuation, calibrated braking, curved roads and uncertainty |
| Predicting completion time | [Measured execution forecasts](../execution-survival.md) | Improve calibration and transfer under changing dynamics |
| Dynamic participants | [CARLA parking traffic](../dynamic-traffic.md); corridor rivals and crossing walkers in BasicSim | Dense urban families, occlusion and camera/LiDAR observations |
| Choosing whether to continue computation | Runtime monitoring and bounded cancellation exist | Learn the value of more search from controlled continuation outcomes |
| Urban task library | Parking and straight lane-transition pilot | Junction, bus passing, roundabout and pickup missions with explicit entry/cancel contracts |
| Racing application | Straight-corridor passing and gap-closure rejection pilot; physical stress tests up to a 33 m/s target expose failures | Cornering, return-to-line, interactive rivals, pit-entry task and A2RL evaluation |
| Physical car | PIX Robo-EV interface identified in the supplied overview | Access, replay/shadow evaluation and controlled physical trials |

## Next experiments

1. Complete cancellation and recovery as a skill, rather than treating braking as
   successful task completion. Validate return/continuation trajectories on curved
   geometry before adding a learned switching policy.
2. Collect forced task/effort/motion outcomes on disjoint route families. Include
   failures and all computation costs; preserve observed execution contracts.
3. Train diffusion and matched direct/autoregressive selectors on the same data.
   Compare with joint non-neural search and motion-only/compute-only ablations.
4. Transfer the same contracts into CARLA using measured physical state and sensor
   timestamps. Keep simulator-state and camera/LiDAR results separate.
5. Evaluate the declared dense urban and racing families, then perform replay and
   shadow-mode checks before requesting controlled PIX trials.

The existing results establish working integration in their stated domains. They
do not establish general superiority of diffusion or real-car readiness. The
moving contract is an execution prerequisite, not itself a trained new policy.
