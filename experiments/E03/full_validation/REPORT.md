# E03 — Full-validation results

Completed all **1,154 clips / 293,753 frames / 131 supplied recording groups** with the original four conditions. No training, tuning, training-set evaluation or test evaluation.

**Finding:** every filtered condition worsens pooled position/velocity RMSE and error SD. Position RMSE also worsens in all 18 movement categories. The selected pilot's velocity/spread improvement does not hold across full validation. Keep the control as the reference; these results do not support adopting the current filter settings.

| Condition | Position RMSE (mm) ↓ | Velocity RMSE (mm/s) ↓ | Position error SD (mm) | Velocity error SD (mm/s) |
| --- | ---: | ---: | ---: | ---: |
| Control | 50.12 | 731.74 | 64.82 | 1149.64 |
| Kalman | 51.75 | 749.22 | 66.67 | 1175.49 |
| Gate | 52.33 | 790.23 | 68.80 | 1253.15 |
| Both | 53.20 | 792.83 | 69.40 | 1256.50 |

SD describes Euclidean joint-error magnitudes; RMSE is per coordinate. Neither is the variation of actual motion.

| Condition | Position P99 (mm) | Velocity P99 (mm/s) | Position mean (mm) | Velocity mean (mm/s) |
| --- | ---: | ---: | ---: | ---: |
| Control | 294.35 | 3200.71 | 57.75 | 533.52 |
| Kalman | 303.01 | 3437.82 | 59.93 | 549.72 |
| Gate | 316.05 | 3356.25 | 58.99 | 550.46 |
| Both | 318.29 | 3396.02 | 60.61 | 554.03 |

Changes against control:

- **Kalman:** position RMSE +3.26%; velocity RMSE +2.39%; velocity SD +2.25%; velocity P99 +7.41%. Position RMSE improved in 9/131 groups; velocity RMSE in 69/131.
- **Gate:** position RMSE +4.40%; velocity RMSE +7.99%; velocity SD +9.00%; velocity P99 +4.86%. Position RMSE improved in 19/131 groups; velocity RMSE in 27/131.
- **Both:** position RMSE +6.14%; velocity RMSE +8.35%; velocity SD +9.30%; velocity P99 +6.10%. Position RMSE improved in 18/131 groups; velocity RMSE in 45/131.

**Why inspect the whole distribution:** both filters reduce mean velocity error on the control's fixed worst 1% by 20.5%, but the fraction above the original P99 threshold rises from 1.00% to 1.16%. Fixing some existing outliers is outweighed by regressions elsewhere. The mean error on the control's worst 1% position observations increases under every treatment.

Gate replaced 28,225/3,818,789 joint observations (0.74%), with 49 forced resets. Both gated conditions use the same decisions.

**Verification:** the control reproduces E02's 50.121564 mm validation RMSE (absolute difference 7.11e-15 mm). All six overlapping pilot cases reproduce their inputs and predictions. All requested clips are accounted for; weights, filter settings and inference code are unchanged. Evaluation/aggregation elapsed time in the completing process was 35.9 minutes, excluding startup, benchmark and final report upload. Cloud spend: $0.

These are paired descriptive comparisons over correlated frames and camera views. They do not establish statistical significance, unseen-athlete generalization, or performance on unlabeled personal footage. Detailed movement, joint, recording-group and paired baseline-tail metrics are retained. Review tradeoffs before tuning or adopting a filter.

[W&B run](https://forge.coreweave.com/wandb/nathanteverett/3d-reconstruction/runs/xq5gayxd) · [exact metrics](results/evaluation.json) · [verification](results/verification.json) · [comparison chart](results/comparison.png) · [error tails](results/error_tails.png) · [movement changes](results/movement_changes.png)
