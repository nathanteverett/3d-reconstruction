# E06 — acceleration regularization comparison

All 1,154 validation clips / 293,753 frames; E05 control. No test use.

| Model / inputs | Position RMSE mm | Velocity RMSE mm/s | Acceleration RMSE mm/s² |
| --- | ---: | ---: | ---: |
| e05 original | 50.97 | 667.19 | 91373.70 |
| e05 matched clean | 50.97 | 667.19 | 91374.25 |
| e05 occluded | 51.15 | 669.09 | 91446.73 |
| acceleration original | 49.86 | 657.30 | 90621.78 |
| acceleration matched clean | 49.86 | 657.32 | 90622.34 |
| acceleration occluded | 50.00 | 658.71 | 90652.32 |

Same architecture, data exposure and five epochs; only predicted-acceleration regularization added. SD, P95/P99, predicted acceleration/jerk, jerk error, velocity-error spike events, high-input-jump and fast-motion subsets, signed speed bias, peak timing/amplitude, coverage and region/action breakdowns are in comparison.json. Lower motion magnitude alone is not success.

[W&B](https://forge.coreweave.com/wandb/nathanteverett/3d-reconstruction/runs/6feeb7e6)

## Original-input accuracy and continuity

| Metric | E05 | Acceleration model |
| --- | ---: | ---: |
| Mean joint position error (mm) | 59.3815 | 57.6862 |
| Position-error SD (mm) | 65.329 | 64.2681 |
| Position-error P99 (mm) | 292.492 | 291.927 |
| Velocity-error SD (mm/s) | 1068.73 | 1058.66 |
| Velocity-error P99 (mm/s) | 2385.87 | 2280.95 |
| Acceleration-error P99 (mm/s²) | 124783 | 97556.3 |
| Jerk-error P99 (mm/s³) | 1.35726e+07 | 9.18198e+06 |
| Predicted acceleration P99 (mm/s²; not error) | 144262 | 127391 |
| Predicted jerk P99 (mm/s³; not error) | 1.19025e+07 | 6.99928e+06 |
| Velocity-error spike events per joint minute | 31.3252 | 22.9573 |
| Spike duration P95 (s) | 0.133333 | 0.166667 |
| Fraction of valid time above spike threshold | 0.0220997 | 0.0193618 |
| Fast-motion signed speed bias (mm/s) | -144.246 | -192.642 |
| Local peak absolute timing difference (s) | 0.0242978 | 0.0248086 |
| Local peak speed ratio | 1.03487 | 1.00529 |
