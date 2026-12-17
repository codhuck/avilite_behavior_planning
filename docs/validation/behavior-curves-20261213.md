# Repeated path corrections on turns and bypasses

13 December 2026. Eight BasicSim conditions combined a 77° bend or a
stationary bus, left or right travel around the bend or obstacle, and a
vehicle offset of 2.7 or 3.4 m. The first car appeared at 1.45 s and
started moving at 7 s. A second car appeared at 5.45 s. The target speed
was 3 m/s. These are scripted tracks with a simplified vector map.

The [fixture](../../scenarios/curve_refresh.py) runs the AVLite behavior
tree, route skills, local planner and controller. The [path fit](../../planning/curve_correction.py)
projects the proposal onto the normals of the original path, retaining the
driven prefix and the last 5 m. Each correction is capped at 35 cm and the
cumulative path change at 45 cm. Tracking error can move the vehicle further.
The [admission check](../../scenarios/moving_refresh.py) requires the same
running request, a fresh observation, an admissible stopping speed and route
clearance. Only an already committed bypass may pass a blocked lane.
A rejected update leaves the active path intact.

## Protocol

Each condition ran four times per schedule. The reference used the same
planning ticks without a model. Each model ran five independent sampling
sessions per drive. Within a session the worker received a second observation
after 150 ms of simulation. Finish kept the first input, refresh transported
the unfinished sample to the new frame and restart discarded six decoder
calls. Each used 12 decoder calls in total, with a 350 ms wall-clock cutoff
for the worker. Encoding costs differ. The cutoff excludes route validation
and actuator latency. No worker missed it.

The timer launched at 1.35, 5.35, 10.35, 12.35 and 14.35 s. Many launches
coincided with waiting. In a second exploratory series we retained the first
launch and triggered the rest at 7, 26, 32 and 38 m of observed route progress
while moving. Each arm therefore encountered its own later states. Both
series reused the same eight conditions. The progress schedule also moves
the replanning ticks of the reference, so compare methods within each series.

| Schedule | Method | Applied / 40 | Drives with ≥2 updates | Mean finish (s) | Median worker (ms) |
| --- | --- | ---: | ---: | ---: | ---: |
| Timer | Reference | — | — | 25.10 | — |
| Timer | Finish | 17 | 6 | 26.18 | 48.95 |
| Timer | Refresh | 8 | 3 | 25.08 | 56.72 |
| Timer | Restart | 8 | 3 | 25.08 | 56.93 |
| Progress | Reference | — | — | 24.96 | — |
| Progress | Finish | 20 | 6 | 26.41 | 55.45 |
| Progress | Refresh | 17 | 6 | 25.56 | 65.13 |
| Progress | Restart | 16 | 6 | 25.51 | 63.98 |

All 64 drives finished within the 35 s observation period without recorded
contact or boundary departure. Each method met the 24 s deadline in two
of eight conditions per schedule. Every applied path matched the suffix
in local planning on the next tick. More accepted updates did not improve
deadline performance. Timing is descriptive because CPU load varied.

In right turn 96110 the progress schedule admitted an 8.75 cm refresh at
19.15 s. Restart failed the stopping-speed check for its own proposal.
Refresh finished at 28.25 s and restart at 27.85 s. Two additional diagnostic
runs reproduced the entire refresh trace and then withheld only that update,
respectively. The latter matched all 383 preceding ticks and finished at
27.85 s. This single case motivates checking the cost of accepting a correction.
There is no demonstrated advantage over restart here.

## Reproduction

Use the AVLite checkout and extended CPU Diffusion Planner environment from
the [crossing study](behavior-loop-20261213.md). Run from the plugin root.
The second environment needs the experimental SamplingSession implementation
and a checkpoint directory containing args.json and model.pth.

```sh
for schedule in timer progress; do
  python tools/check_curve_refresh.py --schedule "$schedule" \
    --python "$DP_PYTHON" --checkpoint "$CHECKPOINT" --output "$OUT/$schedule"
done
```

The recorded runs used two disjoint shards with --parts 2 and --part 0 or 1.
Each shard stores a manifest and a summary. Each drive stores observations,
proposals, accepted paths, steering and telemetry. Use fresh directories
for new experiments. Running the same command resumes completed drives.
