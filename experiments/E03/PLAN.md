# E03 — 2D Kalman and outlier-gate pilot

Revision 5 · 2026-12-02 · Completed four-condition inference experiment; no training.

Executed revision 1 is preserved in [plan_revisions/01_executed.md](plan_revisions/01_executed.md) and the W&B input Artifact. See [REPORT.md](REPORT.md) for the outcome.

Compare control, Kalman only, gate only, and both on the user's existing video and selected high-error validation clips. Keep the pretrained frontend, cached detections, confidence channel, 13-point contract, epoch-5 E02 checkpoint, 27-frame windows and overlap averaging fixed. Use the Mac and record the run/configuration/results in W&B. Source videos, coordinates and personal media remain local.

## Four conditions

| Condition | Coordinates sent to E02 |
| --- | --- |
| Control | Original cached coordinates and scores, unchanged. |
| Kalman | Per-joint constant-velocity Kalman posterior; all finite observations accepted. |
| Gate | Accepted coordinates unchanged; rejected coordinates replaced with a short prediction. |
| Both | Kalman posterior with outlier rejection and short prediction-only intervals. |

The two gated conditions share one gated Kalman reference trajectory and therefore exactly the same rejection/reset decisions. Gate only uses that reference solely for detecting/replacing outliers: accepted outputs remain raw. It is not a stateless threshold, and this design does not isolate alternative gate predictors. Kalman-only has its own ungated state. The experiment separates smoothing of accepted observations from a common outlier-replacement policy.

## Initial settings, fixed before viewing outcomes

State per joint: `(x, y, vx, vy)` in the existing full-image normalized coordinates. Use actual personal-video timestamps and the recorded native rate for dataset clips. Continuous white-acceleration process covariance uses actual `dt`. Measurement standard deviation 0.015 normalized units (8.1 pixels at width 1080), acceleration spectral density 4.0 normalized-coordinate²/s³, initial velocity standard deviation 1.0 normalized-coordinate/s. These are pilot engineering settings, not calibrated variances or optimized parameters.

Gate squared Mahalanobis distance at 13.8155, the nominal 99.9% two-dimensional Gaussian threshold. This does not claim 99.9% empirical coverage. After more than 0.20 s without an accepted observation, reset to the current finite detection with zero velocity rather than extrapolating indefinitely. Record forced resets separately: reacquisition can itself jump. Initialize each joint on the first observed point; no state crosses clip boundaries. Preserve raw detector confidence even at rejected points for this coordinate-only pilot, logging substitutions separately. Confidence-dependent noise or score edits require a separate comparison.

## Selection and evaluation

Before filtered inference, score a bounded, deterministic validation pool: first three lexicographic recording groups per raw action category, one camera selected by a seeded hash per group. Choose the three worst-action representatives by baseline clip p95 joint-distance error, enforcing different actions/groups. For each, choose a different-group control nearest the within-action median. Freeze this selection before running filtered conditions. These are selected diagnostic examples, not a representative full-validation estimate. No test clips or test labels enter selection, tuning or evaluation.

Infer complete clips to warm the filters naturally; show full clips and report a fixed ±0.25 s region around each baseline maximum-error frame. Report coordinate RMSE, mean/p95 joint distance, forward-difference velocity error in mm/s using actual time, and gate/reset counts. Metrics use valid labels and adjacent valid pairs, never crossing recordings. Also report a descriptive velocity cross-correlation lag estimate where sufficiently dynamic; it is not live latency. Personal-video plots show motion proxies and differences, never ground-truth accuracy. Frozen control predictions must reproduce the existing personal demo.

Verify the filter on constant motion, a single gross outlier, causality, long rejection/reacquisition, confidence preservation, and physical-time velocity metrics before running. Benchmark cached personal inference locally. Upload only aggregate metrics, anonymized case tables, configuration, plans and source/provenance digests to W&B Artifacts. Keep all data-derived arrays/videos local.

No tuning, retraining, production adoption or next experiment follows automatically. Review gains and regressions before choosing settings or another run.

## Outcome

Run `cyqpsuzz` completed on the Mac with frozen E02 and fixed settings. The personal control exactly reproduced the prior demo. A 49-clip validation screen selected three hard examples and three typical controls; all seven four-way videos were rendered and fully decoded. Six filter/metric behavior checks passed. Across the 1,326 selected validation frames, position RMSE was 63.38 / 66.96 / 63.42 / 65.44 mm for control / Kalman / gate / both. Corresponding velocity coordinate RMSE was 835.89 / 845.26 / 820.38 / 815.72 mm/s. No filtering condition established an overall accuracy improvement. No tuning, training, test-set use, paid compute or production filter adoption occurred.

## Post-hoc dispersion analysis

The user requested checking whether outliers and standard deviation improved. `TAIL_ANALYSIS.md` and `results/tail_analysis.json` add descriptive position/velocity error SD, quantiles, robust spread, per-case/per-joint summaries and comparisons on the fixed baseline worst 1%. These use saved predictions only. Original conditions, selected cases and all inference results are unchanged. A full-validation follow-up with the same four conditions is proposed, not launched. Revision 2 is preserved in `plan_revisions/02_before_tail_analysis.md`.

## Authorized full-validation follow-up

The user authorized the validation check. A separate [full-validation plan](full_validation/PLAN.md) freezes the same four settings over all 1,154 validation clips, with progress in W&B run `xq5gayxd`. This is an additional evaluation run within E03, not a new architecture experiment. No training-set or test-set evaluation, tuning or retraining is authorized by this step. The completed pilot and tail analysis remain unchanged.

## Full-validation outcome

Run `xq5gayxd` completed all 1,154 clips / 293,753 frames with fixed settings. Control / Kalman / gate / both position coordinate RMSE is 50.12 / 51.75 / 52.33 / 53.20 mm; velocity coordinate RMSE is 731.74 / 749.22 / 790.23 / 792.83 mm/s. Every filter increases both error SDs and both P99s; the pilot's velocity/spread gains do not hold across full validation. The control reproduces E02 and all six overlapping pilot cases reproduce their inputs/predictions. See [full-validation report](full_validation/REPORT.md) and its separately versioned execution plan. Preserve the pilot; no filter adoption, tuning, training or next experiment is selected. Revision 4 is preserved in `plan_revisions/04_before_full_validation_outcome.md`.
