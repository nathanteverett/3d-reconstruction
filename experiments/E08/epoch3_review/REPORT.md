# E08 epoch 3: accuracy and motion tails

Best recorded primary position/velocity RMSE so far; improvements are not uniform across motion and position statistics.

| Checkpoint | Velocity-error P99 (mm/s) |
| --- | ---: |
| E05 epoch 3 | 2385.87 |
| E06 epoch 4 | 2280.95 |
| E07 epoch 5 | 2073.04 |
| E08 epoch 3 | 1990.70 |

| Metric | E07 selected epoch 5 | E08 epoch 3 | Change |
| --- | ---: | ---: | ---: |
| Position coordinate RMSE (mm) | 48.3876 | 47.9066 | -0.99% |
| Mean joint position error (mm) | 56.3636 | 58.2905 | +3.42% |
| Position-error SD (mm) | 62.026 | 59.0538 | -4.79% |
| Position-error P99 (mm) | 283.724 | 268.765 | -5.27% |
| Velocity coordinate RMSE (mm/s) | 646.223 | 642.316 | -0.60% |
| Velocity-error P99 (mm/s) | 2073.04 | 1990.7 | -3.97% |
| Velocity-error spikes per joint minute | 21.119 | 20.3968 | -3.42% |
| Valid-time fraction above spike threshold | 0.0158713 | 0.014218 | -10.42% |
| Raw predicted acceleration P99 (mm/s²) | 128277 | 128924 | +0.50% |
| Raw predicted jerk P99 (mm/s³) | 6.72998e+06 | 7.3284e+06 | +8.89% |
| Jerk-error P99 (mm/s³) | 8.6405e+06 | 9.24308e+06 | +6.97% |
| Fast-motion signed speed bias (mm/s) | -131.768 | -144.334 | +9.54% |

Velocity-error P99 falls **3.97%** versus E07, while raw predicted jerk P99 rises **8.89%** and jerk-error P99 rises **6.97%**. Mean joint position error is also higher despite lower position RMSE and P99. E08 currently leads on primary RMSE and velocity-error tails, but should not be described as the smoothest or best on every metric.

## Definitions and limits

- E05–E07 use their checkpoints selected by minimum validation position RMSE; E08 uses epoch 3, the best so far in its unfinished run.
- E08 has 1,152 validation clips / 293,584 frames versus 1,154 / 293,753 for earlier runs. The final E08 comparison will use common coverage.
- Velocity-error P99 is the 99th percentile of Euclidean 3D velocity-vector errors over valid adjacent joint-frame pairs at native FPS. It is not raw speed or a direct measure of visible jitter.
- Raw acceleration/jerk quantify output motion variation, including real athletic motion. Smaller magnitudes alone are not proof of better reconstruction.
- All E05–E08 saved epoch metrics were checked: E08 epoch 3 has their lowest recorded position/velocity RMSE and velocity-error P99. Earlier runs did not log all temporal metrics at every epoch.
- No new inference, test evaluation or changes to training.

[Exact values and provenance](metrics.json)
