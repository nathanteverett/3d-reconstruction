# E01 — 500 versus 5,000 updates

**5,000 updates produced 71.3% lower training-clip coordinate RMSE: 92.99 → 26.69 mm.**

| Measure | 500 updates | 5,000 updates |
| --- | ---: | ---: |
| Coordinate RMSE | 92.99 mm | 26.69 mm |
| Head coordinate RMSE | 54.28 mm | 21.65 mm |
| Body coordinate RMSE | 95.51 mm | 27.07 mm |
| Training/evaluation time | 20.6 s | 191.2 s |

Same 27-frame model, 799,363 parameters, seed, data, batch size, and fixed learning rate. Only the stopping budget and later evaluation checkpoints changed. Update-500 predictions and weights exactly reproduced the original run. The saved final checkpoint also reproduces its recorded predictions.

These are errors on **one training clip**, measured once per frame after overlap averaging. They do not establish generalization. Reported result is the fixed final update, not the best earlier evaluation; the best measured checkpoint was update 3,000 at 24.79 mm. No cloud spending.

[First run](https://forge.coreweave.com/wandb/nathanteverett/3d-reconstruction/runs/kezva7tn) · [5,000-update run](https://forge.coreweave.com/wandb/nathanteverett/3d-reconstruction/runs/byjg58al)

W&B contains the metrics, interactive comparison, and small result files. Checkpoint and detailed-history uploads stalled, as did output Artifacts; verified local copies and SHA256 hashes are retained. Logging-only recovery did not repeat training.

[Comparison figure](results/byjg58al/comparison.png) · [Exact comparison](results/byjg58al/comparison.json) · [Result snapshots](results/README.md). The [motion animation](runs/byjg58al/reconstruction.gif) is local-only.

[Interactive W&B comparison](https://forge.coreweave.com/wandb/nathanteverett/3d-reconstruction/reports/E01-—-500-vs-5,000-updates--VmlldzoxODM4MzQxOQ==)
