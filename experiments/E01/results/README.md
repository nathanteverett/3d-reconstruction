# E01 result snapshots

These are small exports of the completed runs, checked into Git alongside the source and reports. Files were copied from the local run directories without changing their numeric results. W&B remains the primary experiment viewer; these snapshots preserve evidence if an upload or service is unavailable.

| Run | Updates | Coordinate RMSE | Record |
| --- | ---: | ---: | --- |
| `kezva7tn` | 500 | 92.9938 mm | [Metrics](kezva7tn/metrics.json), [input versions](kezva7tn/input_artifacts.json) |
| `byjg58al` | 5,000 | 26.6899 mm | [Metrics](byjg58al/metrics.json), [comparison](byjg58al/comparison.json), [verification](byjg58al/verification.json) |

All errors are on the same training clip. See the [brief comparison](../COMPARISON_500_5000.md) for interpretation and limitations.

The 500-update checkpoint is versioned in W&B as `nathanteverett/3d-reconstruction/e01-reconstructor:v0`. The 5,000-update checkpoint remains at local path `experiments/E01/runs/byjg58al/model.pt`; its upload stalled. Its SHA256 is `b04fe537af222ef38b33b6f1016dbbb21ec7f10de47831e9daf8da28a357e806`. [Upload status](byjg58al/run.json) distinguishes uploaded results from local files. A hash identifies the checkpoint; it does not make it available from this repository.

No dataset coordinates, footage, pose animations, or model weights are included here.
