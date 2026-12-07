# E02 / E04 / E05 — original-input validation

Same 1,154 clips / 293,753 frames, detected 2D inputs, joint coverage and stitching. Each model trained five epochs; selected checkpoints: E02=5, E04=5, E05=3.

| Metric | Unit | E02 | E04 | E05 | E05 vs E02 |
| --- | --- | ---: | ---: | ---: | ---: |
| Position coordinate RMSE | mm | 50.12 | 51.50 | 50.97 | +1.69% |
| Position mean joint error | mm | 57.75 | 58.75 | 59.38 | +2.82% |
| Position error SD | mm | 64.82 | 67.12 | 65.33 | +0.79% |
| Position error P95 | mm | 146.73 | 149.23 | 150.35 | +2.47% |
| Position error P99 | mm | 294.35 | 302.62 | 292.49 | -0.63% |
| Velocity coordinate RMSE | mm/s | 731.74 | 732.29 | 667.19 | -8.82% |
| Velocity mean joint error | mm/s | 533.52 | 526.35 | 439.57 | -17.61% |
| Velocity error SD | mm/s | 1149.64 | 1153.99 | 1068.73 | -7.04% |
| Velocity error P95 | mm/s | 1559.86 | 1538.40 | 1272.30 | -18.43% |
| Velocity error P99 | mm/s | 3200.71 | 3191.61 | 2385.87 | -25.46% |

E05 versus E02: position RMSE is 0.85 mm worse (+1.69%), velocity RMSE 8.82% lower, velocity-error SD 7.04% lower and velocity P99 25.46% lower. Most position metrics worsen slightly; position P99 improves 0.63%.

E02 versus E05 changes both occlusion augmentation and velocity supervision. E04 versus E05 isolates the added objective under the matched recipe.

Population SD of Euclidean joint-error magnitudes; not output jitter.

E02 acceleration, new input-jump subsets and peak timing were not recorded. Do not infer those comparisons from E04.

Existing aggregates only. No new inference, training, test evaluation or experiment number. One seed; correlated frames/views.

[Exact metrics and provenance](metrics.json)
