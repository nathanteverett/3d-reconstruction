# E08 — 87-frame context comparison

All 1,152 validation clips / 293,584 frames; E07 27-frame control; matched length-eligible coverage. No test use.

| Model / inputs | Position RMSE mm | Velocity RMSE mm/s | Acceleration RMSE mm/s² |
| --- | ---: | ---: | ---: |
| e07 original | 48.39 | 646.31 | 90567.33 |
| e07 matched clean | 48.37 | 646.29 | 90567.73 |
| e07 occluded | 48.57 | 647.79 | 90590.30 |
| context87 original | 47.60 | 642.24 | 90600.58 |
| context87 matched clean | 47.60 | 642.26 | 90601.78 |
| context87 occluded | 47.79 | 643.50 | 90618.52 |

Same attention layout, width, losses and five epochs; context changes 27 to 87. Window counts, optimization updates, frame exposure, overlap averaging and time-table parameter count differ. Both models use the same 1,152 length-eligible validation clips; the two short clips are recorded in coverage.json. SD, P95/P99, predicted acceleration/jerk, jerk error, velocity-error spike events, high-input-jump and fast-motion subsets, signed speed bias, peak timing/amplitude, coverage and region/action breakdowns are in comparison.json. Lower motion magnitude alone is not success.

[W&B](https://forge.coreweave.com/wandb/nathanteverett/3d-reconstruction/runs/5d16a15b)

## Original-input accuracy and continuity

| Metric | E07 (27 frames) | New model (87 frames) |
| --- | ---: | ---: |
| Mean joint position error (mm) | 56.356 | 56.6275 |
| Position-error SD (mm) | 62.0307 | 59.9192 |
| Position-error P99 (mm) | 283.747 | 266.245 |
| Velocity-error SD (mm/s) | 1044.44 | 1041.33 |
| Velocity-error P99 (mm/s) | 2072.42 | 2006.59 |
| Acceleration-error P99 (mm/s²) | 93320.7 | 94257.9 |
| Jerk-error P99 (mm/s³) | 8.63507e+06 | 8.90499e+06 |
| Predicted acceleration P99 (mm/s²; not error) | 128259 | 128476 |
| Predicted jerk P99 (mm/s³; not error) | 6.72737e+06 | 6.91865e+06 |
| Velocity-error spike events per joint minute | 21.0908 | 19.7777 |
| Spike duration P95 (s) | 0.133333 | 0.133333 |
| Fraction of valid time above spike threshold | 0.0158567 | 0.0144856 |
| Fast-motion signed speed bias (mm/s) | -131.974 | -114.038 |
| Local peak absolute timing difference (s) | 0.0240878 | 0.0240395 |
| Local peak speed ratio | 1.02057 | 1.02246 |
