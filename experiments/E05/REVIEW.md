# E05 — velocity supervision

**Complete:** five epochs, 98,355 updates, about 8 hours locally including final evaluation. Epoch 3 selected by validation position RMSE. Same 27-frame architecture and augmentation as E04; added supervised velocity MSE only.

Original-input validation, all 1,154 clips / 293,753 frames:

| Metric | E04 | E05 | Change |
| --- | ---: | ---: | ---: |
| Position RMSE (mm) | 51.50 | 50.97 | −1.02% |
| Velocity RMSE (mm/s) | 732.29 | 667.19 | −8.89% |
| Velocity-error SD (mm/s) | 1153.99 | 1068.73 | −7.39% |
| Velocity-error P99 (mm/s) | 3191.61 | 2385.87 | −25.25% |
| Velocity RMSE on large-2D-change pairs (mm/s) | 2141.56 | 1222.01 | −42.94% |

**Promising:** temporal errors and tails improve, including the fixed large-input-change subset. Equal coverage and both position scores verified. All six original/clean/occluded comparisons finished.

**Tradeoffs:** fast-motion speed underestimation grows (−80.90 → −144.25 mm/s); position mean joint error and P95 slightly worsen despite better RMSE. Nearby peak timing is similar. Acceleration tails improve but are sensitive to known reference-label artifacts. One seed does not establish a reliable generalization gain.

**Personal-video check completed:** at the user’s request, E05 was compared with E02 on IMG_6066 using identical frozen 2D detections. The two fixed wrist steps shrink (514→204 mm and 467→189 mm); the final ankle step grows (197→310 mm). No reference 3D is available, so these are motion diagnostics. [Full video](cache/personal_comparison/IMG_6066_E02_vs_E05.mp4), [half-speed ending](cache/personal_comparison/IMG_6066_jumps_half_speed.mp4), [event table](cache/personal_comparison/REPORT.md). No E05 test evaluation yet; the separate 2D-estimator proposal remains open.

**E02 comparison:** on the same original validation inputs, E05 position RMSE is **0.85 mm worse (+1.69%)**, while velocity RMSE is **8.82% lower**, velocity-error SD **7.04% lower**, and velocity P99 **25.46% lower**. E02→E05 changes both augmentation and loss; E04 remains the control for isolating velocity supervision. [Saved E02/E04/E05 table and definitions](baseline_comparison/REPORT.md), [full-precision values](baseline_comparison/metrics.json).

[W&B](https://forge.coreweave.com/wandb/nathanteverett/3d-reconstruction/runs/7454f0c0) · [Full results](runs/7454f0c0/comparison.json) · [Frozen plan](PLAN.md)
