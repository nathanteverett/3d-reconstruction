# E02 vs E04 — test error distributions

1,144 clips / 279,748 frames; identical original detector inputs. Both checkpoints remain frozen.

| Error metric (lower is better) | E02 | E04 | E04 change |
| --- | ---: | ---: | ---: |
| Position coordinate RMSE (mm) | 51.65 | 51.60 | -0.11% |
| Position mean joint error (mm) | 54.58 | 54.83 | +0.46% |
| Position error SD (mm) | 70.89 | 70.57 | -0.46% |
| Position error P95 (mm) | 154.56 | 157.39 | +1.82% |
| Position error P99 (mm) | 330.87 | 335.72 | +1.47% |
| Velocity coordinate RMSE (mm/s) | 786.76 | 784.98 | -0.23% |
| Velocity mean joint error (mm/s) | 601.88 | 590.93 | -1.82% |
| Velocity error SD (mm/s) | 1222.58 | 1224.50 | +0.16% |
| Velocity error P95 (mm/s) | 1778.60 | 1757.05 | -1.21% |
| Velocity error P99 (mm/s) | 3873.46 | 3782.99 | -2.34% |

SD and percentiles describe Euclidean joint-error magnitudes, not confidence or visible jitter. Velocity errors use adjacent frames and native FPS. Coordinate RMSE averages over x/y/z.

E02 reproduces its original test RMSE; E04 results are reused without inference. No model selection, training or new experiment ID. One seed and the supplied-split limitations apply.

[W&B](https://forge.coreweave.com/wandb/nathanteverett/3d-reconstruction/runs/bf36fa85)
