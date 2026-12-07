# Training-data balance: filename inventory

The 60/20/20 split policy is agreed. Sampling changes below remain proposals; no broader training has started.

| Training category | Apparent recording groups | Camera-view files |
| --- | ---: | ---: |
| Running | 159 | 636 |
| Each skating jump (six types) | 20 | 238–240 |
| Each throw family (five types, including `_error` variants) | 17–18 | 136–144 |
| `Comb` | 6 | 72 |

Total: 374 filename groups and 2,856 video files. Groups remove the camera suffix within each partition/directory/action/trial; they are not a verified count of independent performances. Exact category counts for all three partitions are in [inventory.json](inventory.json). All 18 raw filename categories occur in every partition.

The paper reports 4 running, 8 track-and-field, and 12 skating cameras; running is 120 FPS and the other sports are 60 FPS. Thus file, frame, duration, and recording counts represent different training distributions. It also reports only one track-and-field athlete; oversampling cannot add athlete diversity. [Source: Table 2](https://arxiv.org/html/2503.07499v3#S3.T2)

**Proposed response:** retain ordinary masked coordinate MSE. After checking valid-window counts and movement-family definitions, discuss movement-balanced sampling, then recording/view/window selection within a movement. Consider mild balancing rather than automatically giving rare categories equal weight. Log overall and per-movement validation RMSE, plus an explicitly labeled equal-movement average. Evaluate the original validation/test partitions without resampling.

Do not delete `_error` files merely because of their name; verify what those labels mean. The `Comb` category also needs interpretation before defining movement families. Athlete identity, valid coverage, and exact sampling weights remain unresolved.
