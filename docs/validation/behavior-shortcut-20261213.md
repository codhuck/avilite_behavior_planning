# Earlier turn on the surveyed bend

In the [previous experiment](behavior-divergence-20261213.md) four slow
leads prevented a 24 s finish. This comparison keeps their scripts, the
54 m reference line's permitted area, endpoint, 3 m/s cap, and stop test.
The planner sees vehicle tracks from LiDAR and crossing evidence from
RGB and LiDAR. The audit alone uses the scripted actor centres.

## Decision

At an upstream yield stop the [policy](../../planning/traffic_shortcut.py)
checks the observed leader's speed, age, identity and uncertainty. It
estimates when the leader will clear the bend assuming constant speed.
A risk of missing the deadline triggers a candidate, including when the
leader has yet to move. This estimate cannot authorize motion.

The [trial](../../scenarios/traffic_shortcut.py) checks the candidate
against the original polygon and retained-steering stops before changing
the next follow route. A smooth inward offset of up to 2.2 m reduces its
length to 52.899 m. Tracking and the crossing gate stay in the original
coordinate system. The pace arm also changes the following speed ceiling
within the stopping envelope and adjusts the speed gain after separation.
The old gain resumes before terminal braking. A pilot gain of 4 produced
a 3.03 m/s peak. The final matrix uses 1.85. Both pilots are excluded.

## Results in seconds

| Lead | Previous | Earlier turn | Earlier turn with pacing | Optimistic bound on earlier turn |
|---|---:|---:|---:|---:|
| early | 30.05 | 29.05 | 27.05 | 24.186 |
| queue | 35.80 | 34.55 | 32.70 | 29.624 |
| restart | 33.30 | 32.05 | 31.05 | 27.925 |
| reserve-lead | 34.20 | 33.20 | 31.95 | 28.861 |

Both controls with a moving lead took 23.65 s on the original line.
Both stationary controls waited through the 45 s horizon. Across 16
runs there were no contacts, overlaps or boundary exits. On the four
slow leads the minimum vehicle clearance decreased from 4.275 to 3.233 m.
The smallest road-edge distance in the paced runs was 0.904 m.
Each condition was run once per arm, on one pad with scripted traffic.

## Interpreting the bounds

The [offline audit](../../tools/audit_traffic_shortcut.py) computes
the earliest six consecutive scans where the lead could clear the
whole route. Until then it bounds longitudinal progress at each 50 ms
step using the 3 m/s speed cap and 5 m centre spacing plus 0.4 seconds
of travel and braking at 3 m/s². It relaxes spacing and the release
threshold by 0.2 m. The speed in this calculation is forward displacement
per step divided by step duration. Recorded speeds and progress are
checked separately.

At the last step before potential release, discs cover the route with
0.5 m tracking tolerance plus half a sample interval in metres. The
audit combines independent forward and lateral maxima, then allows
a straight chord at full speed and instant stopping 0.8 m from the
goal. This lower bound assumes the tested path, following order and
discrete braking constraint. Other paths require their own checks.

A separate test asks whether the ego could be ahead at the section
11.5 m downstream after the stopped choice. It allows a centre interval
wider than the admissible one, using two points of a 1.38 m disc
inscribed in the car plus its edge allowance. Each recorded interval
uses the most favourable longitudinal position of each traffic box.
The heading-independent ego disc, tracking allowance and 1 m gap still
exclude an ahead crossing there. This result is specific to the surveyed
lanes and forward motion. It does not rule out an independent road.

## Reproduction

Use a dedicated idle CARLA 0.9.16 server with rendering enabled. The
runner loads its own OpenDRIVE pad. From the plugin checkout run

```bash
python tools/check_traffic_shortcut.py --port 2290 --output /tmp/avlite-shortcut
python tools/audit_traffic_shortcut.py /tmp/avlite-shortcut
python -m pytest --rootdir=.. --import-mode=importlib -q tests/test_traffic_shortcut.py
```

The runner resumes matching cases and refuses mixed source hashes.
The audit checks the complete matrix, matches common traffic frames,
replays tracking and policy decisions, and reprocesses three saved
RGB and LiDAR pairs per drive. The policy is experimental and is
only enabled by this runner.
