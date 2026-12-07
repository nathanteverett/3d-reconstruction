# E04 — Image-occlusion training

All 1,154 validation clips / 293,753 frames. No test use.

| Model / input | Position RMSE (mm) | Velocity RMSE (mm/s) |
| --- | ---: | ---: |
| baseline original | 50.12 | 731.74 |
| baseline matched clean | 50.12 | 731.81 |
| baseline occluded | 50.32 | 737.24 |
| augmented original | 51.50 | 732.29 |
| augmented matched clean | 51.49 | 732.36 |
| augmented occluded | 51.67 | 736.65 |

Both models see identical inputs in each condition. The synthetic challenge covers one projected body joint for 0.1–0.3 seconds per clip, then uses actual frozen-estimator outputs and scores. Matched clean reruns isolate backend differences. Original validation includes existing natural occlusions, but has no verified visibility labels for a separate natural-occlusion score.

Checkpoint selection used original-input validation RMSE only. Region, movement, joint, recovery and error-tail breakdowns are in comparison.json. Changes in overall metrics may dilute a short intervention; inspect covered and recovery regions too.

The architecture, 27-frame context, five-epoch recipe and position loss are unchanged. Review clean-input tradeoffs and personal-video behavior before choosing another experiment.

[W&B run](https://forge.coreweave.com/wandb/nathanteverett/3d-reconstruction/runs/2a69d9a3)
