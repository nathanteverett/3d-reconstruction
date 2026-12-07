# E08 — final held-out test

**Frozen E08 epoch 5; no training or test-based selection.**
1,142 test clips / 279,578 frames; two clips totaling 170 frames excluded by the pre-existing 87-frame no-padding rule.

| Metric | Validation reference | Test |
| --- | ---: | ---: |
| Position (mm) coordinate RMSE | 47.5990 | 48.4922 |
| Position (mm) mean joint error | 56.6275 | 51.6854 |
| Position (mm) error SD | 59.9192 | 66.2051 |
| Position (mm) error P95 | 141.1614 | 144.0434 |
| Position (mm) error P99 | 266.2447 | 300.3387 |
| Velocity (mm/s) coordinate RMSE | 642.2379 | 674.2702 |
| Velocity (mm/s) mean joint error | 391.2123 | 442.3026 |
| Velocity (mm/s) error SD | 1041.3268 | 1080.8744 |
| Velocity (mm/s) error P95 | 1115.8272 | 1266.7186 |
| Velocity (mm/s) error P99 | 2006.5923 | 2380.3185 |
| Acceleration (mm/s²) coordinate RMSE | 90600.5774 | 89027.6558 |
| Acceleration (mm/s²) mean joint error | 18459.0257 | 21855.2223 |
| Acceleration (mm/s²) error SD | 155835.3561 | 152643.7675 |
| Acceleration (mm/s²) error P95 | 47835.8804 | 56764.5627 |
| Acceleration (mm/s²) error P99 | 94257.9013 | 115773.9949 |
| Jerk-error P99 (mm/s³) | 8904986.2546 | 11044719.5656 |
| Predicted jerk P99 (mm/s³; not error) | 6918649.4929 | 8155252.0090 |
| Predicted acceleration P99 (mm/s²; not error) | 128475.5588 | 123608.7994 |
| Velocity-error spikes per joint-minute | 19.7777 | 30.6980 |
| Spike duration P95 (s) | 0.1333 | 0.1333 |
| Fast-motion signed speed bias (mm/s) | -114.0384 | -437.4937 |
| Local peak absolute timing difference (s) | 0.0240 | 0.0263 |
| Local peak speed ratio | 1.0225 | 0.9649 |

Validation and test are different partitions, not paired samples. Values use camera-frame, hip-relative coordinates; no Procrustes or scale alignment. SD/P95/P99 are distributions of Euclidean joint errors. Adjacent native-time derivatives use valid endpoints and never cross clips. Predicted derivative magnitudes alone are not accuracy.

Original cached detections; no synthetic occlusion, filtering or presentation smoothing. Diagnostic thresholds are inherited from training. All 181,366 complete windows are averaged uniformly before each frame is scored once. E07 was not tested or selected against this result.

The supplied release split does not establish unseen-athlete generalization. Earlier E02/E04 work used this test partition, so this is the first E08 evaluation, not a claim that the test data was never examined during the entire project. E02/E04 published full-test scores include two additional short clips and are not direct matched rankings.

The selected model remains unchanged regardless of this result.

[W&B](https://forge.coreweave.com/wandb/nathanteverett/3d-reconstruction/runs/e70c2353)
