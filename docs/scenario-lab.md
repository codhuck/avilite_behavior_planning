# Scenario lab

Run the planning stack under controlled conditions, inspect the complete trace,
and keep a small reproducible case when a drive fails its criteria. The same
runner supports BasicSim and a CARLA physics adapter.

## Start with a comparison

From the plugin directory in the AVLite Python environment:

```bash
python tools/run_scenarios.py suite \
  data/scenarios/light-and-crossing.yaml \
  data/scenarios/delayed-observations.yaml \
  --seeds 0 1 2 --strategies road-rules road-tree --output logs/comparison
```

Open `logs/comparison/report.html` in a browser. It is a standalone local file;
there is no service, external JavaScript or account requirement. Select a run,
play or scrub its trace, inspect behavior reasons and signal states, and compare
speed histories. `comparison.json` and `metrics.csv` contain the numeric results.
The preview samples at most 351 frames per run; evaluation uses every frame.

Comparisons pair strategies only when their resolved `case_id` matches. Missing
or duplicate cases are reported as unpaired/ambiguous. Errors remain in the
counts. The report gives descriptive medians, not significance tests or a claim
that the two implementations are independent planning methods. `road-rules`
and `road-tree` implement the same rules with different structure.

For an existing run or suite:

```bash
python tools/run_scenarios.py report logs/comparison
```

## Find and reduce a failed drive

The stress template varies pedestrian start, speed and position, light release
time and observation dropout duration. Search evaluates both strategies for each
seed and stops after a complete pair has revealed a driving failure. It stops on
runtime errors too, but does not classify an import/connection error as a driving
counterexample.

```bash
python tools/run_scenarios.py search data/scenarios/pedestrian-stress.yaml \
  --trials 6 --output logs/search
```

Exit code 1 means at least one run failed; it is expected when a counterexample
is found. `summary.json` lists `counterexamples` and the trial budget used.
The supplied template with seed 1 leaves a stationary pedestrian on the crossing.
Waiting avoids a collision, but violates the mission's completion/waiting limits.
That is a useful negative scenario, not evidence that the car should drive on.

```bash
python tools/run_scenarios.py minimize \
  logs/search/001-road-rules-seed1/manifest.json \
  --max-runs 16 --output logs/reduced
```

Reduction first verifies the saved assets, source/dependency fingerprint and an
exact replay. It then removes individual actors and observation faults while
preserving the original driving failure types. `--target completion` can narrow
this to one failure type. Runtime errors never qualify as preserved failures.
The budget includes baseline and final confirmation runs.

`minimization.json` records every attempted removal, the budget and whether a
complete one-deletion pass finished. The result is not a global mathematical
minimum. `minimal/manifest.json` is independently replayable, and
`minimal/report.html` explains the retained failure. Reduction currently supports
only deterministic BasicSim. A source change requires a new baseline run.

## CARLA

The adapter requires a matching CARLA Python API/server; live checks used 0.9.16.
Use a dedicated idle server. It refuses an existing vehicle, walker, sensor or
walker controller, acquires a local process lease, and checks that no other client
advances simulation frames. It never terminates another process or container.

```bash
python tools/run_scenarios.py suite \
  data/scenarios/carla-light-and-crossing.yaml \
  data/scenarios/carla-delayed-observations.yaml \
  --seeds 0 --strategies road-rules road-tree --output logs/carla-comparison
```

The 65-second delayed-observation case currently misses its completion deadline
on CARLA 0.9.16; it remains a negative regression case.
`carla-observation-recovery.yaml` uses an explicit 80-second budget for the same
fault sequence and checks eventual recovery. These are separate acceptance
conditions; passing recovery does not make the deadline failure pass.

The scenario explicitly opts into `carla.generate_opendrive: true`. The adapter
generates the scenario's road, sets a fixed simulation step, spawns its own ego
and NPCs, and runs AVLite perception/coordinator/planning/control. It destroys
its actors and restores the original map, settings and weather on normal exit
or a Python exception. Failure to restore is reported as an error. A forced kill,
server crash or a non-cooperating second client can prevent cleanup; this is why
a dedicated server is required.

The ego uses CARLA vehicle dynamics. NPCs are CARLA actors moved along explicit
kinematic trajectories with physics disabled; they are not reactive traffic.
Their measured positions and actual blueprint dimensions feed observation history
and the independent body-footprint audit. The two coordinate systems are converted
explicitly (AVLite y/yaw signs are opposite CARLA). Actual actor dimensions may
differ from the BasicSim fixture dimensions and are recorded in the trace.

Signals are a controlled observation timeline, **not** rendered lamp inference.
No camera or LiDAR detector is run. Observations are labelled `origin="scenario"`.
Delay reads the past recorded actor state with its capture time; dropout invalidates
the observation channel while physical actors and audit continue. The generated
road does not promise visible traffic-light meshes or a realistic city scene.

The first adapter deliberately shares BasicSim's geometry limits: one straight,
constant-width driving lane, crossings and traffic-light stations. The shared
audit now also supports STOP-sign dwell; the new STOP suite has been run on
BasicSim, not yet on CARLA. Curved/tapered roads and multi-road junctions are refused. Existing
urban CARLA sensor tools, racing and parking scenarios remain separate tools.

CARLA replay reruns identical inputs and evaluates criteria again. Its report
also compares trace hashes, but does not demand byte-identical physics trajectories.
`replay_mode="criteria"` distinguishes it from BasicSim's exact-trace replay.
The runtime result records CARLA version and NPC blueprints.

## Metrics

In addition to completion, contact episodes, non-green entries, occupied-crossing
entries, off-road/stopped time and clearance, the audit records:

- elapsed simulation time and transitions from moving to stopped;
- peak acceleration, deceleration and absolute jerk from speed differences;
- minimum closing TTC proxy: body clearance divided by radial closing speed,
  evaluated only while objects approach one another.

Comfort values are diagnostic unless the scenario declares their optional
acceptance limits. A limit failure remains a failed run even if the route is
completed. STOP passages include the longest continuous dwell and its required
duration; the report's event selector jumps to each passage. See
[the combined regulatory suite](regulatory-scenarios.md).

The TTC proxy is not a collision prediction;
finite-difference comfort values depend on dt and simulator noise. Collision
checking uses sampled 2D footprints, not a continuous collision proof. Heading
interpolation takes the shortest angle across the ±π boundary.

Scenario data and actor trajectories are authored inputs, not sensor accuracy
evidence. The search is bounded seeded sampling, not an adversarial optimizer.
Do not interpret a passing controlled suite as a real-road safety guarantee.

See [the format reference](scenarios.md) and [recorded checks](validation/scenario-lab-20261129.md).
