# E07 — alternating-attention comparison

All 1,154 validation clips / 293,753 frames; E06 control. No test use.

| Model / inputs | Position RMSE mm | Velocity RMSE mm/s | Acceleration RMSE mm/s² |
| --- | ---: | ---: | ---: |
| e06 original | 49.86 | 657.30 | 90621.78 |
| e06 matched clean | 49.86 | 657.32 | 90622.34 |
| e06 occluded | 50.00 | 658.71 | 90652.32 |
| alternating original | 48.39 | 646.22 | 90543.93 |
| alternating matched clean | 48.37 | 646.21 | 90544.33 |
| alternating occluded | 48.57 | 647.70 | 90566.92 |

Same data exposure, loss coefficients, parameter count, context and five epochs; four full-attention blocks replaced by S-T-S-T attention. SD, P95/P99, predicted acceleration/jerk, jerk error, velocity-error spike events, high-input-jump and fast-motion subsets, signed speed bias, peak timing/amplitude, coverage and region/action breakdowns are in comparison.json. Lower motion magnitude alone is not success.

[W&B](https://forge.coreweave.com/wandb/nathanteverett/3d-reconstruction/runs/0f104d29)

## Original-input accuracy and continuity

| Metric | E06 | Alternating model |
| --- | ---: | ---: |
| Mean joint position error (mm) | 57.6862 | 56.3636 |
| Position-error SD (mm) | 64.2681 | 62.026 |
| Position-error P99 (mm) | 291.927 | 283.724 |
| Velocity-error SD (mm/s) | 1058.66 | 1044.24 |
| Velocity-error P99 (mm/s) | 2280.95 | 2073.04 |
| Acceleration-error P99 (mm/s²) | 97556.3 | 93386.6 |
| Jerk-error P99 (mm/s³) | 9.18198e+06 | 8.6405e+06 |
| Predicted acceleration P99 (mm/s²; not error) | 127391 | 128277 |
| Predicted jerk P99 (mm/s³; not error) | 6.99928e+06 | 6.72998e+06 |
| Velocity-error spike events per joint minute | 22.9573 | 21.119 |
| Spike duration P95 (s) | 0.166667 | 0.133333 |
| Fraction of valid time above spike threshold | 0.0193618 | 0.0158713 |
| Fast-motion signed speed bias (mm/s) | -192.642 | -131.768 |
| Local peak absolute timing difference (s) | 0.0248086 | 0.0241001 |
| Local peak speed ratio | 1.00529 | 1.0203 |
