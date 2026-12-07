# E03 — Four-way 2D filtering pilot

**Follow-up completed:** [full validation](full_validation/REPORT.md) covers all 1,154 clips and finds that every current filtering variant worsens pooled position/velocity RMSE and error SD. The six-clip pilot below is preserved as originally measured.

**Initial settings did not establish an overall accuracy improvement.** Gate-only largely preserved position accuracy and slightly reduced velocity error; Kalman smoothing worsened position accuracy. No tuning or retraining was performed.

| Input treatment | Position RMSE (mm) ↓ | Velocity RMSE (mm/s) ↓ |
| --- | ---: | ---: |
| Control | **63.38** | 835.89 |
| Kalman only | 66.96 | 845.26 |
| Gate only | 63.42 | 820.38 |
| Both | 65.44 | **815.72** |

Pooled coordinate metrics on **six selected validation clips / 1,326 frames**, not the full validation set. Three hard cases (Axel, Toeloop, Comb) and three within-action typical controls were selected using baseline errors from a fixed 49-clip pool, before examining filtered results. No test clips were used.

- Kalman-only increased position RMSE on all six clips. Gate-only improved one; both improved one.
- At the baseline's worst Axel event (fixed ±0.25 s), gate-only reduced position RMSE **184.91 → 175.07 mm**, while full-clip error increased **81.71 → 83.45 mm**. A local improvement can coexist with an overall regression.
- The personal video has **no reference 3D**, so its plots do not measure accuracy. The gate replaced **178 / 11,674 joint observations (1.52%)**, with eight forced resets after prolonged rejection. Gate-only uses prediction at rejected points and leaves accepted detections untouched; both gated conditions share the same decisions.
- Unchanged control predictions exactly reproduced the previous personal demo. Detector scores, model weights and original caches are unchanged. The selected validation groups are distinct; six behavior checks passed. [Verification](results/verification.json).

All settings are pilot choices. Results are conditional on this motion/noise/gate recipe and a model trained on raw inputs; they do not show that Kalman filtering cannot help. Inspect rejection/reset moments and fast direction changes before a separately versioned tuning run. Production filtering remains unselected.

**Follow-up spread analysis:** gate-only reduced position-error SD just 0.3%. Both reduced velocity-error SD 5.2% and P99 10.4%, while increasing mean/P95 velocity error. This suggests improvement at some extremes, with regressions elsewhere. [Brief tail analysis and broader-evaluation proposal](TAIL_ANALYSIS.md).

[W&B run](https://forge.coreweave.com/wandb/nathanteverett/3d-reconstruction/runs/cyqpsuzz) · [fixed settings](config.json) · [aggregate metrics](results/summary.json) · [per-case results](results/evaluation.json)

Local comparison videos: [personal](cache/media/personal_comparison.mp4), [hard Axel](cache/media/hard_01_comparison.mp4), [hard Toeloop](cache/media/hard_02_comparison.mp4), [hard Comb](cache/media/hard_03_comparison.mp4). Typical controls: [Axel](cache/media/typical_01_comparison.mp4), [Toeloop](cache/media/typical_02_comparison.mp4), [Comb](cache/media/typical_03_comparison.mp4). Each shows all four conditions simultaneously, with 2D overlays above 3D outputs. Source footage and derived media remain local.
