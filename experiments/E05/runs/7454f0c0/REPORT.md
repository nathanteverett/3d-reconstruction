# E05 — supervised velocity comparison

All 1,154 validation clips / 293,753 frames; E04 control. No test use.

| Model / inputs | Position RMSE mm | Velocity RMSE mm/s | Acceleration RMSE mm/s² |
| --- | ---: | ---: | ---: |
| e04 original | 51.50 | 732.29 | 96256.50 |
| e04 matched clean | 51.49 | 732.36 | 96259.33 |
| e04 occluded | 51.67 | 736.65 | 96664.09 |
| velocity original | 50.97 | 667.19 | 91373.70 |
| velocity matched clean | 50.97 | 667.19 | 91374.25 |
| velocity occluded | 51.15 | 669.09 | 91446.73 |

Same architecture, data exposure and five epochs; only supervised velocity MSE added. SD, P95/P99, high-input-jump and fast-motion subsets, signed speed bias, peak timing/amplitude, coverage and region/action breakdowns are in comparison.json. Lower motion magnitude alone is not success.

[W&B](https://forge.coreweave.com/wandb/nathanteverett/3d-reconstruction/runs/7454f0c0)
