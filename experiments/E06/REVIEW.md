# E06 — acceleration regularization review

All five epochs / 98,355 updates and six validation conditions completed locally in approximately **7.87 hours**. Selected **epoch 4** using original-input validation position RMSE. No test evaluation.

| Run | Selected epoch | Original-input validation position RMSE (mm) |
| --- | ---: | ---: |
| E02 | 5 | 50.1216 |
| E04 | 5 | 51.4974 |
| E05 | 3 | 50.9707 |
| E06 | 4 | **49.8601** |

All use the same 1,154 validation clips / 293,753 frames and unique-frame overlap-stitching evaluation. E05 is the matched control for the acceleration penalty; comparisons with E02 also change augmentation and velocity supervision. E06 epoch 5 is **50.4192 mm**; its selected result comes from epoch 4. E05 epoch 5 is 51.4671 mm. Selecting by the same validation rule permits different best epochs.

| Metric on original inputs | E05 selected | E06 selected | Change |
| --- | ---: | ---: | ---: |
| Position RMSE (mm) | 50.9707 | 49.8601 | −2.18% |
| Velocity RMSE (mm/s) | 667.1854 | 657.2954 | −1.48% |
| Velocity-error P99 (mm/s) | 2385.8720 | 2280.9515 | −4.40% |
| Acceleration-error P99 (mm/s²) | 124782.89 | 97556.34 | −21.82% |
| Jerk-error P99 (mm/s³) | 13572597.21 | 9181975.03 | −32.35% |
| Velocity-error spike events / joint minute | 31.3252 | 22.9573 | −26.71% |
| Valid time above spike threshold | 2.2100% | 1.9362% | −12.39% |
| Spike duration P95 (s) | 0.1333 | 0.1667 | +25.00% |
| Fast-motion signed speed bias (mm/s) | −144.25 | −192.64 | More underestimation |

Predicted jerk magnitude P99 also falls **41.19%**, but raw motion magnitude is not accuracy. Fewer spike events coexist with longer P95 duration; the fraction of affected time improves. Local peak timing changes from 24.30 to 24.81 ms absolute offset and local peak speed ratio from 1.0349 to 1.0053. Mean position error and position-error SD improve; position P99 changes little.

The results support further visual review of acceleration regularization. They do not establish that genuine fast movements are fully preserved or that IMG_6066's terminal occlusion is fixed. One seed, supplied release validation, and known reference-derivative artifacts limit conclusions. No new context length, physics constraint, output filter, or next experiment is selected.

The final W&B upload wait timed out after computation. The result artifact was already COMMITTED: all ten files, including the five epoch checkpoints, match local checksums. Completion bookkeeping was reconciled without repeating training/evaluation; the original error is preserved in the completion audit.

[W&B](https://forge.coreweave.com/wandb/nathanteverett/3d-reconstruction/runs/6feeb7e6) · [Full tables](runs/6feeb7e6/REPORT.md) · [Exact results](runs/6feeb7e6/comparison.json) · [Completion audit](runs/6feeb7e6/completion_verification.json) · [Remote completion state](runs/6feeb7e6/wandb_completion_state.json)
