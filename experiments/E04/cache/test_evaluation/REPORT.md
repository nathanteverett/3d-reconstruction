# E04 — held-out test

All 1,144 clips / 279,748 frames. Frozen validation-selected epoch 5; original cached inputs.

| Test position coordinate RMSE | E02 (previously recorded) | E04 |
| --- | ---: | ---: |
| mm | 51.65 | 51.60 |

E04 minus E02: -0.06 mm (-0.11%).

| E04 error statistic | Position (mm) | Velocity (mm/s) |
| --- | ---: | ---: |
| coordinate rmse | 51.60 | 784.98 |
| mean joint error | 54.83 | 590.93 |
| joint error sd | 70.57 | 1224.50 |
| p95 | 157.39 | 1757.05 |
| p99 | 335.72 | 3782.99 |

E02 test velocity/tail metrics were not recorded in the original test evaluation; its validation values are not test comparators.

One seed and the supplied split; no unseen-athlete claim. Test results do not change the evaluated checkpoint or configuration.

[W&B](https://forge.coreweave.com/wandb/nathanteverett/3d-reconstruction/runs/ba0c5551)
