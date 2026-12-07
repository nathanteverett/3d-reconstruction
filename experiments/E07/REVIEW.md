# E07 — alternating-attention review

Completed all five epochs / 98,355 updates locally. Selected **epoch 5**. Same 27-frame context, 799,363 parameters, data/augmentation exposure, objective coefficients and optimizer recipe as E06; only attention grouping changes from four full-attention blocks to S→T→S→T. Final validation includes all **1,154 clips / 293,753 frames** and all six conditions. E06's control score reproduces exactly. No test evaluation.

| Original-input validation metric | E06 selected epoch 4 | E07 selected epoch 5 | Change |
| --- | ---: | ---: | ---: |
| Position RMSE (mm) | 49.8601 | 48.3876 | −2.95% |
| Velocity RMSE (mm/s) | 657.2954 | 646.2231 | −1.68% |
| Position-error SD (mm) | 64.2681 | 62.0260 | Lower |
| Position-error P99 (mm) | 291.927 | 283.724 | Lower |
| Velocity-error P99 (mm/s) | 2280.9515 | 2073.0415 | −9.11% |
| Jerk-error P99 (mm/s³) | 9181975.03 | 8640504.67 | −5.90% |
| Velocity-error spike events / joint minute | 22.9573 | 21.1190 | −8.01% |
| Valid time above spike threshold | 1.9362% | 1.5871% | −18.03% |
| Spike duration P95 (s) | 0.1667 | 0.1333 | −20.00% |
| Fast-motion signed speed bias (mm/s) | −192.64 | −131.77 | Less underestimation |
| Total measured training/evaluation time (hours) | 7.87 | 6.45 | −18.04% |

E07 original-input position RMSE by epoch: **55.0651, 48.6265, 48.6947, 48.9799, 48.3876 mm**. Epoch-5 comparison is E06 50.4192 versus E07 48.3876 mm; the main table follows each experiment's agreed validation-selection rule.

Runtime: **5.59 hours** training plus epoch validation, then **0.86 hours** final comparison. Saved all five epoch checkpoints and full tables. W&B reports finished; `e07-alternating-results:v0` is COMMITTED and all ten file digests match. No upload recovery or repeated computation was needed.

Interpretation: this run improves position/velocity errors and several continuity metrics while lowering total runtime. Fast-motion underestimation is reduced, but not eliminated. Not every motion statistic improves: predicted acceleration P99 rises slightly (127391→128277 mm/s²), and local peak speed ratio shifts from 1.0053 to 1.0203; local absolute peak timing improves slightly (24.81→24.10 ms). One seed and supplied-release validation do not establish a universal architecture ranking or unseen-athlete generalization. E07 has not yet been rendered on IMG_6066.

The prior **37.33-hour estimate** concerns an **81-frame full-attention 3D reconstructor**, not the frozen 2D estimator: approximately **32.41 hours of 3D training plus 4.92 hours of 3D validation/comparison**, reusing cached 2D detections. No 2D inference is included. It is not an estimate for an 81-frame alternating model; that requires a fresh benchmark and explicit short-clip/exposure policy. No subsequent training experiment is selected.

[W&B](https://forge.coreweave.com/wandb/nathanteverett/3d-reconstruction/runs/0f104d29) · [Full tables](runs/0f104d29/REPORT.md) · [Exact comparison](runs/0f104d29/comparison.json) · [Artifact verification](runs/0f104d29/wandb_verification.json)


## Matched frozen E07/E08 test follow-up — December 7, 2026

Frozen E07 epoch 5 scored **50.8674 mm position coordinate RMSE** versus E08's **48.4922 mm** on the same **1,142 test clips / 279,578 frames**. E08 minus E07 is **-4.67%** for this metric. Both checkpoints were selected on validation before testing. Full mean-error, SD, tail, velocity and continuity metrics are in the [matched report](test_evaluation/REPORT.md) and [W&B](https://forge.coreweave.com/wandb/nathanteverett/3d-reconstruction/runs/8afc155d). Both models use identical input/target frames and diagnostic thresholds. E08 remains the validation-selected app model.
