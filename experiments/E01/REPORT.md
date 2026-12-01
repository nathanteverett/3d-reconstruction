# E01 — First full-attention pilot

Historical 500-update report. The completed follow-up is documented in the [500-versus-5,000 comparison](COMPARISON_500_5000.md); the original findings below are preserved.

**The pipeline learns and runs cheaply on this Mac; the one-clip reconstruction is still rough.**

[W&B training run](https://forge.coreweave.com/wandb/nathanteverett/3d-reconstruction/runs/kezva7tn) · [2D preparation run](https://forge.coreweave.com/wandb/nathanteverett/3d-reconstruction/runs/a75sm44x)

| Measure | Result |
| --- | --- |
| Training-clip coordinate RMSE | **587.4 → 93.0 mm** |
| Constant training-mean pose | 213.0 mm |
| Head coordinate RMSE | 54.3 mm |
| Model | 799,363 parameters; 27 frames; 13 joints; four full-attention blocks |
| Local training | 500 updates in **20.6 seconds**, including evaluation |
| Benchmark | 39 ms/update; batch 4; M1 GPU; no implicit CPU fallback |
| Sampled GPU driver memory | 145 MB at step boundaries; not a true peak measurement |
| Cloud spending | **$0** |

One training clip: 186 frames at 60 FPS, using frozen ViTPose predictions and image-only RT-DETR crops. Scores above evaluate each frame once after averaging overlapping-window predictions. They are **coordinate RMSE, not MPJPE**, and are not held-out accuracy.

The model beats the constant-pose baseline, but wrists remain particularly inaccurate (129/150 mm coordinate RMSE). Loss is still decreasing; this run does not establish convergence or adequate capacity for diverse motion. Four correctness checks passed, and the reloaded checkpoint reproduced predictions exactly.

**Proposed next step, not started:** train the same 27-frame configuration longer to test whether further optimization reduces the remaining error before changing context or capacity. Context comparisons will use fresh models at each length.

[Local-only reconstruction animation](runs/kezva7tn/reconstruction.gif) · [Learning curve](results/kezva7tn/learning_curve.png) · [Exact metrics](results/kezva7tn/metrics.json)

Run inputs: plan `e01-plan:v0`, source `e01-source:v1`, frontend `e01-frontend:v0`, data manifest `e01-data-manifest:v0`. Outputs: `e01-reconstructor:v0`, `e01-results:v0`. All are under `nathanteverett/3d-reconstruction`. Raw footage, labels, cached coordinates, and motion visuals remain local.
