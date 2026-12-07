# E07 versus E08 — frozen matched test

**Both checkpoints were selected at epoch 5 using validation. No training or test-based checkpoint selection.**

Same 1,142 test clips / 279,578 frames / 3,634,514 valid joint positions. The two 84/86-frame clips are excluded only to match E08 coverage; E07 could process them.

| Metric | E07: 27 frames | E08: 87 frames |
| --- | ---: | ---: |
| Position (mm) coordinate RMSE | 50.8674 | 48.4922 |
| Position (mm) mean joint error | 53.9780 | 51.6854 |
| Position (mm) error SD | 69.6336 | 66.2051 |
| Position (mm) error P95 | 153.6625 | 144.0434 |
| Position (mm) error P99 | 324.8173 | 300.3387 |
| Velocity (mm/s) coordinate RMSE | 680.8972 | 674.2702 |
| Velocity (mm/s) mean joint error | 463.1692 | 442.3026 |
| Velocity (mm/s) error SD | 1084.5909 | 1080.8744 |
| Velocity (mm/s) error P95 | 1331.3541 | 1266.7186 |
| Velocity (mm/s) error P99 | 2475.1280 | 2380.3185 |
| Acceleration (mm/s²) coordinate RMSE | 88982.7058 | 89027.6558 |
| Acceleration (mm/s²) mean joint error | 22364.0177 | 21855.2223 |
| Acceleration (mm/s²) error SD | 152491.3654 | 152643.7675 |
| Acceleration (mm/s²) error P95 | 58857.1737 | 56764.5627 |
| Acceleration (mm/s²) error P99 | 116649.4225 | 115773.9949 |
| Jerk-error P99 (mm/s³) | 10934347.7258 | 11044719.5656 |
| Predicted jerk P99 (mm/s³; not error) | 8173206.0849 | 8155252.0090 |
| Predicted acceleration P99 (mm/s²; not error) | 124809.8227 | 123608.7994 |
| Velocity-error spikes per joint-minute | 34.1484 | 30.6980 |
| Spike duration P95 (s) | 0.1333 | 0.1333 |
| Fraction of valid time above spike threshold | 0.0255 | 0.0225 |
| High-input-jump mean position error (mm) | 100.7464 | 91.5774 |
| High-input-jump mean velocity error (mm/s) | 1205.9518 | 1196.4935 |
| Fast-motion mean position error (mm) | 76.9397 | 75.7536 |
| Fast-motion mean velocity error (mm/s) | 1426.5140 | 1380.9705 |
| Fast-motion signed speed bias (mm/s; target 0) | -454.0767 | -437.4937 |
| Local peak absolute timing difference (s) | 0.0261 | 0.0263 |
| Local peak speed ratio (target 1) | 0.9665 | 0.9649 |

E08 position coordinate RMSE differs from E07 by -4.67% on these matched test frames. Other metrics must be read separately; lower predicted acceleration/jerk magnitude alone is not better reconstruction.

SD/P95/P99 describe Euclidean joint-error distributions, not variation across random seeds. Native-time adjacent differences use valid endpoints and never cross clips. Velocity-error tails are not direct visible-jitter measurements. Signed speed bias targets zero; local peak speed ratio targets one.

Original cached 2D detections, camera-frame hip-relative targets, unchanged confidence and masks; no filtering, augmentation, alignment or extra smoothing. E07 uses 249,886 complete 27-frame windows; the existing E08 result uses 181,366 complete 87-frame windows. Each model uniformly averages its overlapping predictions before each source frame is scored once. Identical diagnostic thresholds and input/target fingerprints are checked. Different overlap patterns and training exposure accompany the context change.

The E08 result is reused from its verified artifact without rerunning inference. This is a descriptive comparison of two fixed models on the supplied release split, not an independent-sample significance claim or proof of unseen-athlete generalization. This test partition was examined earlier in E02/E04/E08 work. The app remains on its validation-selected E08 model; no test-based replacement is automatic.

[Full metric table, including joint and diagnostic subsets](results/all_metrics.csv) · [Movement table](results/per_action.csv)

[E07 test W&B](https://forge.coreweave.com/wandb/nathanteverett/3d-reconstruction/runs/8afc155d) · [E08 test W&B](https://forge.coreweave.com/wandb/nathanteverett/3d-reconstruction/runs/e70c2353)
