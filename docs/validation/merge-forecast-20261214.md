# Forecasting the return to the original lane in Town10

The [previous transfer experiment](behavior-town10-20261214.md) exposed a
missed cost. On a 72 m corridor the fitted selector expected a bypass to
take 26.55 s. It took 38.90 s. The car could enter the second lane but
had to yield on the way back.

## Decision at rest

The optional `merge` policy in `scenarios/town_choice.py` runs only when the
same entry checks allow a choice. It retains the fitted main-road estimate,
deadline rule and 250 ms hysteresis. It replaces the bypass estimate with
a calibrated travel time plus a forecast of the hold before returning.
The weights remain frozen. This experiment uses a regression and a
constant-velocity projection, without a diffusion network.

The policy fits a line to the most recent rear-surface LiDAR measurements.
It projects the lead vehicle through the final 5 m of the approach to the
return gate. The relative motion is linear in this approximation, so checking
the interval between endpoint separations covers the whole approach. The
test uses the same 8 m rear and 13 m forward window as the live guard, a
4 m vehicle length and twice the fit residual as padding. The residual
does not capture uncertainty in the future speed.

The reference free bypass at 72 m reached the 46 m gate in 18.20 s and
finished 11.35 s later. Extrapolation to other gate locations uses the
measured 2.79 m/s free speed. Worker wait shifts the arrival time before
projecting the lead. During a conflict the car must wait for the rear to
clear the forward boundary and for six fresh scans. A partial or complete
restart costs up to the calibrated launch time. A stopped leader in the
window has no projected release. All calculations use the current track,
survey and timing estimates. Script names, future poses and true speeds
stay in the runner and audit. New observations still govern the turn.

## Matched trials

The primary grid has return gates at 40 and 52 m, each with 26 m left to
the goal. The corresponding route lengths are 66 and 78 m. The leader starts
at 18 m and travels at 0.40, 1.35, 1.85 or 2.55 m/s. The eight combinations
share one road. The prior 46 m gate with a 1.65 m/s leader is a separate
development check. The car starts at rest. The 32 s deadline and all other
[scoring thresholds](behavior-town10-20261214.md) apply to every run.

Each condition runs with the original rules, frozen selector and return
forecast. A separate probe requests the bypass whenever admitted, even if
all policies picked the main road. It measures duration independently of
policy choice. Compare absolute errors on the same completed probes using
the old model, calibration alone and calibration plus projected waiting.
A 50 s recording limit in the primary experiment is kept separate from
the 65 s duration measurements. A timeout is never treated as a finish.

## Reproduction

Use an empty, dedicated Town10HD_Opt server running CARLA 0.9.16.
Set MODEL to the JSON from the [fork fit](behavior-selector-20261214.md).
Run from the plugin directory. The output directories must be new.

```bash
OUT=$(mktemp -d)
python tools/check_town_choice.py --model "$MODEL" --merge-suite --prepare early \
  --output "$OUT/early"
python tools/audit_town_choice.py --model "$MODEL" --merge-suite --prepare early \
  --output "$OUT/early"
python tools/check_town_choice.py --model "$MODEL" --merge-suite --prepare early \
  --policies probe --horizon 65 --output "$OUT/probe"
python tools/audit_town_choice.py --model "$MODEL" --merge-suite --prepare early \
  --policies probe --output "$OUT/probe"
python tools/check_town_choice.py --model "$MODEL" --merge-suite --prepare early \
  --cases gate52_v135 --horizon 65 --output "$OUT/extended"
python tools/audit_town_choice.py --model "$MODEL" --merge-suite --prepare early \
  --cases gate52_v135 --output "$OUT/extended"
python -m pytest --rootdir=.. --import-mode=importlib -q \
  tests/test_town_choice.py tests/test_merge_forecast.py
```

The audit recalculates rankings from the saved tracks and checks the script,
worker state, terminal dwell and scores. It cannot reconstruct point clouds.
A forecasted delay includes lost speed and acceleration. The trace field
`merge_s` counts only the duration of the explicit yield state. Compare
`predicted_s` with completed probe travel time, not `delay_s` with `merge_s`.

## Results on the eight new combinations

The mean absolute bypass duration error was 8.76 s for the previous model,
5.81 s with only the free-speed calibration, and 0.70 s with the return
forecast. Four probes yielded on return and four did not. The forecast
correctly classified all eight. The revised selector bypassed four times
instead of six. Each of the three policies completed seven of eight drives
within 50 s and five within the 32 s deadline. There is no demonstrated
deadline benefit. These scripted, constant-speed tests on one straight
road do not establish generalization to interacting traffic or new maps.
