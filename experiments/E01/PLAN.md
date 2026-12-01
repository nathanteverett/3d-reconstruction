# E01 — Full-attention local pilot

Date: 2026-11-30  
Status: **5,000-update training, verification, and W&B comparison completed. Checkpoint upload stalled; verified local copy retained.**  
Plan revision: 8 — records the completed 5,000-update comparison; executed revision 7 preserved  
Executed plan: [revision 5](plan_revisions/005.md). W&B preparation `a75sm44x`, pilot `kezva7tn`; exact input versions in [the run record](runs/kezva7tn/input_artifacts.json).

## Question and scope

Can an independently implemented full-attention reconstructor learn from actual frozen 2D detections on one inspected training clip, and what does that workload cost on this Mac?

This is a bounded pipeline, optimization, and compute check. It is not a generalization evaluation or a comparison of attention mechanisms. Review E01 before selecting another experiment. The later context experiment uses a **fresh 3D model for each context length** (D26); learned position-table resizing is irrelevant. The pretrained 2D estimator stays frozen.

## Selected E01 settings

The user instructed us to start after the encoding discussion. The following are concrete pilot settings, not claims of optimality or permanent choices for later experiments. [config_5000.json](config_5000.json) is the active training configuration. The original [config.json](config.json) remains unchanged as the preparation and 500-update baseline configuration.

| Component | E01 setting and reason |
| --- | --- |
| Data | AthletePose3D training clip `S1/Axel_10_cam_1`: 186 frames at 60 FPS, unrotated. One clip isolates whether the pipeline can learn before broader training. No validation/test frames are used. |
| Frozen frontend | `usyd-community/vitpose-base-simple`; frozen RT-DETR `PekingU/rtdetr_r50vd_coco_o365` supplies image-only person boxes. Pin exact model revisions before inference. Select the largest person initially, then maximum overlap with the preceding box. Inspect identity/crop continuity. Ground-truth projections never supply inputs or crops. |
| Skeleton | Twelve COCO body points plus the fixed equal-weight ear-midpoint head (D25). Raw target mapping is resolved by each file's landmark names. |
| Confidence | Keep detector scores. Head score is the minimum of the two ear scores, a conservative feature rather than a calibrated probability. Low confidence does not erase valid 3D supervision. Fail for nonfinite inputs or absent person detection rather than silently fabricate data. |
| Input | `[B,27,13,3]`: aspect-preserving image normalization `2*(u,v)/width - (1,height/width)`, plus confidence. No extra anatomical input points. |
| Targets | Thirteen 3D camera-frame points, x right/y down/z forward. Subtract mapped hip midpoint, convert mm to metres. Preserve one output per input frame. |
| Encoder | Four independent pre-LayerNorm full joint-time attention blocks, width 128, four heads, FFN expansion four, GELU. Each sequence contains 351 tokens. This compact setting starts the capacity/cost review. |
| Encodings/head | Learned joint and learned time tables, normal initialization std 0.02; shared linear coordinate head after final LayerNorm. Learned tables have literature precedent; no checkpoint transfer is planned between context lengths. |
| Objective | Coordinate MSE over valid 3D joints only; exclude invalid values before subtraction. No velocity loss, kinematic constraint, or confidence-weighted loss. |
| Training | Fresh seed 42 model; AdamW, learning rate 0.001, weight decay 0.01, batch 4, float32, gradient norm clip 1, no dropout or augmentation. Fixed-rate bounded fitting check, not an optimized training recipe. |
| Windows | All 160 contiguous full windows within this training clip; sample uniformly with replacement. No cross-clip windows or padding. |
| Stop rule | 5,000 total updates, at most one hour of training, or immediately on nonfinite loss/gradients. A failure or incomplete fit is reported; no automatic sweep or second experiment. |
| Evaluation | At updates 0, 100, 250, 500, 1,000, 2,000, 3,000, 4,000, and 5,000 (plus the last step if stopped), stitch all overlapping predictions by uniform averaging and report coordinate RMSE in mm over the 186 unique frames. Inspect per-joint/head errors and a ball-and-stick animation. |
| Baselines | Initial untrained model, zero coordinates, and a constant per-joint mean pose fitted to this same training clip. These diagnose learning; none measure held-out accuracy. |

## Execution and capacity review

1. Cache and pin the frozen frontend weights; version this plan, configuration, source, and detector manifest in W&B. Extract real detections, inspect an overlay of detections against labels, record data hashes and validity.
2. Verify meaningful correctness checks: bidirectional influence, preserved output shape, missing-target loss/gradient handling, and independent context tables.
3. Benchmark the full training step on the Mac with five warm-up and twenty timed updates, including input transfer, forward/backward, clipping, and optimizer work. Synchronize MPS for timing. Sample allocated/driver memory at step boundaries and label it as sampled, not true peak memory. Disable implicit model CPU fallback; CPU data/heatmap postprocessing remains explicit.
4. Use a disposable benchmark model, then initialize the training model fresh with seed 42. Record parameter count, estimated 5,000-update runtime, finite gradients, and measured throughput. Continue locally if practical; stop for discussion if it would exceed the 12-hour preference or needs cloud. No paid resources.
5. Run the single bounded learning check, evaluate the fixed final update, and save checkpoint, numerical results, and local animation. Log curves and versions in W&B.
6. Review whether error decreases and beats the constant-pose baseline, whether reconstructed motion is consistent with those numbers, and whether local runtime is practical. A one-clip fit does not establish sufficient capacity for diverse athletes or a preferred attention mechanism.

## Versioning and data handling

W&B destination: `nathanteverett/3d-reconstruction`, group `E01`, distinct preparation and pilot job types within the same experiment. Existing authentication verified. Every attempt gets a new run ID; failed runs are preserved. Run records pin exact input artifact versions and source/configuration hashes. Preparation and pilot runs freeze their own source snapshots so subsequent edits cannot rewrite run provenance.

Upload plans, source, configuration, weight/source manifests, scalar metrics, and trained model checkpoints. Keep released videos, labels, cached detections, and visualizations of those data local; version their paths and hashes in a manifest. This respects the release's redistribution restriction while retaining traceability.

Environment: local Python 3.12.16, PyTorch 2.15.0, Transformers 4.57.6, W&B 0.31.2. Exact dependencies are in [environment.lock.txt](environment.lock.txt). Apple M1, 16 GB; MPS availability and a tiny arithmetic check passed with device access enabled. The completed E01 benchmark measured 39 ms/update at batch 4; see the outcome. This does not predict arbitrary larger-model costs.

## Controlled follow-up — 500 versus 5,000 updates

The user requested 5,000 updates and a comparison with the first run in W&B. Train from the same seed-42 initialization for 5,000 total updates; this is a fresh run with identical architecture, cached detections/targets, batch size, optimizer, learning rate, and sampling seed. Only the stopping budget and later evaluation checkpoints change. No new context length or attention variant is selected.

Preserve baseline `kezva7tn`, its plan `e01-plan:v0`, source `e01-source:v1`, and original data manifest `e01-data-manifest:v0`. Reuse and hash-check that data manifest. Because the preparation manifest also hashes its original configuration and preparation code, keep those files unchanged; version the active training configuration separately as `e01-run-config` and record its exact version for the new run.

Benchmark again on the Mac before training. Preserve an audit checkpoint at update 500 to compare predictions and weights with the original run. At update 5,000, report the final checkpoint, not the best earlier evaluation. Compare overall/head/body/per-joint coordinate RMSE, full learning curves, runtime, and a local motion rendering; all errors remain training-clip errors. Add a W&B comparison report with both runs and versioned comparison artifacts. Raw footage, poses, and motion animations stay local; scalar charts and summaries can be uploaded.

Prior throughput projects roughly 3–4 minutes of training, but use the new benchmark. Stop at 5,000 total updates or the existing one-hour/nonfinite guard. Do not automatically tune the learning rate, continue beyond the budget, or launch another experiment.

## First-run outcome (preserved)

**Completed:** [brief report](REPORT.md), [W&B run](https://forge.coreweave.com/wandb/nathanteverett/3d-reconstruction/runs/kezva7tn). After 500 updates, unique-frame training coordinate RMSE decreased from 587.4 to 93.0 mm, versus 213.0 mm for a constant mean pose. Training and evaluation took 20.6 seconds; no cloud spend. The fit remains rough, especially at wrists. Four correctness checks passed and checkpoint reloading reproduced predictions exactly. This is one training clip, not generalization evidence. The user subsequently authorized the 5,000-update follow-up above; its outcome is recorded below and the original result remains unchanged.

## 5,000-update outcome

Run `byjg58al` completed 5,000 updates in 191.2 seconds on the Mac. Final coordinate RMSE is 26.69 mm versus 92.99 mm for `kezva7tn` (71.3% lower); head RMSE is 21.65 versus 54.28 mm. Both refer to the same training clip, not held-out performance. The update-500 predictions and weights match the first run exactly; the final saved checkpoint reloads exactly. The best evaluated checkpoint was update 3,000 at 24.79 mm, so the final 5,000-update score is not a cherry-picked minimum. Error improved substantially but did not decrease monotonically late in training.

[Brief comparison](COMPARISON_500_5000.md). Input versions: plan `e01-plan:v2`, source `e01-source:v2`, active config `e01-run-config:v0`, frontend `e01-frontend:v0`, data manifest `e01-data-manifest:v0`. W&B contains the metrics, interactive report, and small result files. Output Artifact uploads and direct uploads of the checkpoint/detailed history stalled. The verified checkpoint and complete results remain local, with hashes and upload status in the run record; no new model/results Artifact is claimed. Logging-only recovery repeated no training updates. This is an operational deviation from the intended output-Artifact versioning, not a change to the experiment.

No further run is selected. Next discussion: review the remaining motion errors and decide whether to move to a broader training subset with a verified held-out split before the planned context/attention comparisons.
