# E09 — five additional epochs: result review

**Keep E08 epoch 5 for the demo/distribution.** All five additional epochs are complete; none improves the agreed validation position RMSE. Best new checkpoint: epoch 9, **47.7045 mm**, versus **47.5990 mm** at original epoch 5 (+0.22%). Selected checkpoint bytes match original E08. Final six-condition comparison is complete; W&B is finished and all 10 result-artifact file digests are verified. Runtime: 18.84 h training/epoch validation + 2.37 h final comparison = 21.20 h.

| Epoch | Training RMSE mm | Validation RMSE mm | Velocity RMSE mm/s | Velocity-error P99 mm/s |
| --- | ---: | ---: | ---: | ---: |
| 5 | 15.21 | 47.60 | 642.24 | 2006.59 |
| 6 | 15.35 | 47.95 | 642.81 | 2013.46 |
| 7 | 14.89 | 48.01 | 643.06 | 2020.34 |
| 8 | 14.44 | 47.72 | 642.71 | 2018.85 |
| 9 | 14.07 | 47.70 | 642.41 | 2014.21 |
| 10 | 13.85 | 47.78 | 642.67 | 2017.31 |

Epoch 10 reduces training position error by 8.94%, but validation position error is 0.39% worse. Velocity-error P99 and spike frequency do not improve in any added epoch. Epoch-10 jerk-error P99 falls 2.13% and predicted-jerk P99 falls 3.45%, so continuity changes are mixed. Smaller predicted derivatives alone do not establish more accurate motion.

Same 1,152 validation clips / 293,584 frames; no test use or cloud spend. Resumed original E08 with AdamW state, 87-frame context and unchanged architecture/data/losses. The 500-update ramp to 0.0001 and cosine decay to 0.00001 fit within five epochs. The interrupted 0.00001 fixed-rate attempt is preserved separately and did not initialize this attempt.

This result supports keeping E08 for release. It does not prove that longer training or more model capacity can never help.

Because original epoch 5 remains selected, the final selected-model/control comparison uses identical weights. The epoch 6–10 table above measures the effect of further training; identical final comparison scores are not evidence that the newly trained checkpoints were unchanged.

[Full epoch table](attempts/cosine_restart/results/epoch_comparison.csv) · [Machine-readable review](attempts/cosine_restart/results/continuation_review.json) · [W&B](https://forge.coreweave.com/wandb/nathanteverett/3d-reconstruction/runs/7201bd88)
