# E08 — 87-frame context review

Completed December 6, 2026, about 05:13 Pacific. All five epochs / 71,615 updates finished; **epoch 5** selected by minimum validation coordinate RMSE. The six-condition comparison covers the same **1,152 clips / 293,584 frames** for both models. E07's matched control reproduces exactly; the selected E08 score reproduces within floating-point precision. No test evaluation.

| Original-input validation metric | E07, 27 frames, epoch 5 | E08, 87 frames, epoch 5 | Change |
| --- | ---: | ---: | ---: |
| Position coordinate RMSE, mm | 48.3867 | 47.5990 | −1.63% |
| Mean joint position error, mm | 56.3560 | 56.6275 | +0.48% |
| Position-error SD, mm | 62.0307 | 59.9192 | −3.40% |
| Position-error P99, mm | 283.7471 | 266.2447 | −6.17% |
| Velocity coordinate RMSE, mm/s | 646.3075 | 642.2379 | −0.63% |
| Mean joint velocity error, mm/s | 402.8519 | 391.2123 | −2.89% |
| Velocity-error SD, mm/s | 1044.4379 | 1041.3268 | −0.30% |
| Velocity-error P99, mm/s | 2072.4164 | 2006.5923 | −3.18% |
| Velocity-error spikes / joint minute | 21.0908 | 19.7777 | −6.23% |
| Time above fixed velocity-error threshold | 1.5857% | 1.4486% | −8.65% |
| Jerk-error P99, mm/s³ | 8,635,070 | 8,904,986 | +3.13% |
| Predicted jerk P99, mm/s³ | 6,727,372 | 6,918,649 | +2.84% |
| Fast-motion signed speed bias, mm/s | −131.97 | −114.04 | Less underestimation |

Position RMSE by epoch: **52.80 → 49.45 → 47.91 → 48.15 → 47.60 mm**. Epoch 3 retains the lowest velocity-error P99 (1990.70 versus epoch 5's 2006.59 mm/s); selection remains based on position RMSE, as agreed.

Synthetic-occlusion findings are mixed. Across the whole perturbed validation set, position RMSE improves **48.57→47.79 mm**. For the specifically targeted joint/time observations, occluded position RMSE is slightly worse (**60.65→61.08 mm**) and velocity-error P99 rises **2830.10→2919.34 mm/s**. For joints whose projected locations are covered by a patch, position RMSE improves **62.61→62.15 mm**. These subsets have paired clean controls in the exact comparison; the result does not establish that longer context solves occlusion recovery.

Measured runtime: **18.79 hours** for training and epoch validation, plus **1.60 hours** final comparison, total **20.39 hours** (about 20 h 23 min). E07 took 6.45 hours overall. Context changes windows/updates per epoch, frame exposure and overlap averaging; this is not a pure isolation of additional temporal evidence. Both use the same four blocks, width, objectives and five-epoch recipe. No cloud spend.

Interpretation: modest improvement in coordinate RMSE and several error tails, with less fast-motion underestimation. Average joint position error and jerk tails worsen slightly. One seed and supplied-release validation do not establish a universal ranking, unseen-athlete generalization or a publication advantage. No IMG_6066 inference or subsequent training experiment was launched during this review.

W&B was checked after completion: run **finished**, result artifact **COMMITTED**, all five epoch checkpoints retained. The automatic verification confirms all ten artifact file digests match local files. Training/evaluation did not need to be repeated.

[W&B](https://forge.coreweave.com/wandb/nathanteverett/3d-reconstruction/runs/5d16a15b) · [Full tables](runs/5d16a15b/REPORT.md) · [Exact comparison](runs/5d16a15b/comparison.json) · [Artifact verification](runs/5d16a15b/wandb_verification.json)


## Final authorized test follow-up — December 7, 2026

Frozen epoch 5: **48.4922 mm position coordinate RMSE**, **51.6854 mm mean joint error**, **674.2702 mm/s velocity coordinate RMSE**. Covers 1,142 test clips / 279,578 frames; two short clips excluded using the existing eligibility rule. No model change, training or test-based selection. All six result-artifact file digests verified. [Test report](test_evaluation/REPORT.md), [W&B](https://forge.coreweave.com/wandb/nathanteverett/3d-reconstruction/runs/e70c2353).


## Matched frozen E07/E08 test follow-up — December 7, 2026

Frozen E07 epoch 5 scored **50.8674 mm position coordinate RMSE** versus E08's **48.4922 mm** on the same **1,142 test clips / 279,578 frames**. E08 minus E07 is **-4.67%** for this metric. Both checkpoints were selected on validation before testing. Full mean-error, SD, tail, velocity and continuity metrics are in the [matched report](../E07/test_evaluation/REPORT.md) and [W&B](https://forge.coreweave.com/wandb/nathanteverett/3d-reconstruction/runs/8afc155d). Both models use identical input/target frames and diagnostic thresholds. E08 remains the validation-selected app model.
