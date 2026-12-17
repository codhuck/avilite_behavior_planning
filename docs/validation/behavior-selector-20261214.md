# Choosing a road behind a lead vehicle

The optional `SelectorTrial` compares two decisions at a stopped fork. One
continues behind the lead vehicle. The other requests a prepared detour.
Both runs use the same AVLite controller, worker, entry checks and endpoint.
A score can request a turn. The asynchronous job and the live admission
checks still have to succeed.

## Fitting the selector

We used the earlier development and stress recordings for training. The
stress set is therefore no longer a test set for this policy. Of 24 pairs,
two had no available detour and one had no request. The fit used the other
21 pairs, including five with a moving leader. The two drives in each pair
share the traffic script. They are independent CARLA runs and can differ
slightly in vehicle pose and perception.

For each pair we use the first stopped request from the fixed main-road
drive. Inputs include the remaining route length, the travel profile for
the bend, the observed lead motion and the time remaining to the deadline.
The main-road model learns the correction to free travel time using
iteratively reweighted ridge regression with Huber loss. The branch model
learns the median correction to its travel profile after subtracting the
scheduled preparation delay. An unfinished or invalid action incurs the
remaining recording horizon. This is a capped cost, not an observed finish.

At runtime an available plan has zero wait. For a pending or unstarted job
we use the median delay between request and selection in five earlier
on-demand builds. All five took one 50 ms simulation step. This estimate
does not measure CPU latency. The worker must actually complete before use.
The selector keeps the main road if it predicts arrival on time. Otherwise
it requests a detour if this meets the deadline or saves more than 250 ms.
Each poll recomputes the choice. Future departures, scripted obstructions,
scenario names and actor labels are excluded from the inputs.

## Reproduction

Run from the plugin directory. Set ARCHIVE to the fixed fork matrix, OUTCOME
to the earlier forecast experiment and ASYNC to the background preparation
experiment. The first command needs only saved recordings. The second needs
an idle, dedicated CARLA 0.9.16 server and temporarily changes its map.
The third replays the measurements offline.

```bash
OUT=$(mktemp -d)
python tools/train_fork_selector.py --archive "$ARCHIVE" --validation "$OUTCOME/validation" \
  --new "$OUTCOME/new" --timing "$ASYNC/drives/timing.csv" --out "$OUT"
python tools/check_fork_selector.py --validation "$OUTCOME/validation" --model "$OUT/selector.json" \
  --output "$OUT/live" --port 2290
python tools/audit_fork_selector.py --validation "$OUTCOME/validation" --model "$OUT/selector.json" \
  --output "$OUT/live"
python -m pytest --rootdir=.. --import-mode=importlib -q tests/test_fork_selector.py tests/test_async_fork.py
```

## Interpretation

The archived eight-pair evaluation uses earlier fixed-policy outcomes.
It charges the scheduled preparation delay from the corresponding script.
The learned choice, the same choice with zero delay, and the rules each
met five deadlines. Always requesting an available branch met six. Staying
on the main road met two. These configurations were studied in earlier
work. The online comparison uses separate settings and new seed identifiers
on the same surveyed fork. Both online arms compute scores, but only the
learned arm uses them to choose a road.

| Traffic | Deadline (s) | Rules (s) | Learned (s) |
| --- | ---: | ---: | ---: |
| Slow lead, prepared route | 26 | 29.25 | 24.05 |
| Slow lead, on demand | 25 | 27.05 | 24.05 |
| Faster traffic | 25 | 23.65 | 23.65 |
| Queue | 27 | 24.05 | 24.05 |
| Entry occupied | 29 | 26.45 | 26.45 |
| Obstruction after entry | 26 | 30.95 | 30.95 |

All twelve drives finished within the motion limits. The learned selector
met five deadlines and the rules met three. Only the slow-lead scripts
changed the road choice. Recalculating each score without the extra wait
changed no road preferences. This comparison does not establish a benefit
from pricing preparation time. Both policies missed the deadline after
the late obstruction. There was one run per arm and configuration on one
test surface at up to 3 m/s.
