# E09 — E08 five-epoch continuation with a fresh cosine cycle

All 1,152 validation clips / 293,584 frames; E08 epoch-5 control; matched length-eligible coverage. No test use.

| Model / inputs | Position RMSE mm | Velocity RMSE mm/s | Acceleration RMSE mm/s² |
| --- | ---: | ---: | ---: |
| e08 original | 47.60 | 642.24 | 90600.58 |
| e08 matched clean | 47.60 | 642.26 | 90601.78 |
| e08 occluded | 47.79 | 643.50 | 90618.52 |
| continued original | 47.60 | 642.24 | 90600.58 |
| continued matched clean | 47.60 | 642.26 | 90601.78 |
| continued occluded | 47.79 | 643.50 | 90618.52 |

Same 87-frame context, attention layout, width, data, augmentation and losses. Continue the E08 epoch-5 weights and AdamW state for five more full epochs with a 500-update ramp from 0.00001 to 0.0001 followed by cosine decay to 0.00001. The ramp is included in the five-epoch budget. The interrupted constant-rate attempt is preserved separately and contributes no weights to this run. The parent best checkpoint remains eligible; this is not equivalent to training from scratch with a ten-epoch cosine schedule. Both models use the same 1,152 length-eligible validation clips; the two short clips are recorded in coverage.json. SD, P95/P99, predicted acceleration/jerk, jerk error, velocity-error spike events, high-input-jump and fast-motion subsets, signed speed bias, peak timing/amplitude, coverage and region/action breakdowns are in comparison.json. Lower motion magnitude alone is not success.

[W&B](https://forge.coreweave.com/wandb/nathanteverett/3d-reconstruction/runs/7201bd88)

## Original-input accuracy and continuity

| Metric | E08 (epoch 5) | Selected model (epochs 5–10) |
| --- | ---: | ---: |
| Mean joint position error (mm) | 56.6275 | 56.6275 |
| Position-error SD (mm) | 59.9192 | 59.9192 |
| Position-error P99 (mm) | 266.245 | 266.245 |
| Velocity-error SD (mm/s) | 1041.33 | 1041.33 |
| Velocity-error P99 (mm/s) | 2006.59 | 2006.59 |
| Acceleration-error P99 (mm/s²) | 94257.9 | 94257.9 |
| Jerk-error P99 (mm/s³) | 8.90499e+06 | 8.90499e+06 |
| Predicted acceleration P99 (mm/s²; not error) | 128476 | 128476 |
| Predicted jerk P99 (mm/s³; not error) | 6.91865e+06 | 6.91865e+06 |
| Velocity-error spike events per joint minute | 19.7777 | 19.7777 |
| Spike duration P95 (s) | 0.133333 | 0.133333 |
| Fraction of valid time above spike threshold | 0.0144856 | 0.0144856 |
| Fast-motion signed speed bias (mm/s) | -114.038 | -114.038 |
| Local peak absolute timing difference (s) | 0.0240395 | 0.0240395 |
| Local peak speed ratio | 1.02246 | 1.02246 |
