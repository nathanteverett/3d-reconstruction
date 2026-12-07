# E03 — Full validation with fixed filters

Revision 2 · 2026-12-02 · Authorized by “Do the validation check.”

Evaluate **all 1,154 validation clips / 293,753 frames / 131 supplied recording groups** under control, Kalman, gate, and both. This expands the E03 evaluation population, not the architecture or filter settings. Preserve the completed pilot and its results. No training, training-set evaluation, test-set evaluation, parameter tuning, frontend inference or cloud compute.

Use the same frozen epoch-5 E02 checkpoint, cached inputs, native frame rates, 13 joints, confidence scores, filter implementation/settings, batch 32 and all-window averaging. The gate-only and combined conditions retain the same rejection decisions and 0.20-second reset rule. Reset state at each clip boundary. Do not discard difficult frames or clips based on predictions.

## Execution and provenance

Benchmark a validation clip on this Mac before the full pass. Verify checkpoint, frozen source, original E03 filter/settings and each input cache hash. Preserve a separate output and checkpoint per complete clip so a stopped evaluation can resume without recomputing verified work. Failed/incomplete clips block completion rather than being silently skipped. Keep dataset identities, arrays and footage local; W&B gets aggregate metrics and anonymous clip/group IDs, configuration, plan, code and provenance digests.

The control must reproduce E02's recorded full-validation coordinate RMSE (50.12156417903691 mm) within 0.0001 mm; the six overlapping pilot cases must reproduce their saved outputs/metrics within numerical tolerance. Any failure of these checks is investigated before interpreting treatment differences.

## Report

For each condition report pooled position and velocity coordinate RMSE; mean, population SD (`ddof=0`), median, unscaled MAD, IQR, P95, P99 and maximum of Euclidean joint-error magnitudes. Velocity uses adjacent valid frame pairs and native elapsed time, never crossing clip boundaries. Report the same metrics by action and joint, plus recording-group summaries and paired improved/worsened clip/group counts. Summarize rejection and reset frequency.

Select the baseline worst ceil(1%) of position observations and velocity observations separately, once across validation, and compare all conditions on those same indices. Also report exceedance of each baseline P99 threshold. Retain the exact valid-point masks and all-window coverage. Pooled frame/joint statistics are descriptive; correlated cameras and frames are not independent experimental repetitions. Existing source/group-identity limitations remain, and this does not establish unseen-person/action generalization.

Log progress and final comparison tables/plots to a new run in the existing **E03** W&B group. Finalize artifacts and a brief report after coverage, baseline reproduction and numerical checks pass. Review before any tuning or adoption.

## Outcome

Full coverage completed and verification passed. [REPORT.md](REPORT.md) records the complete comparison; executed revision 1 is preserved in `plan_revisions/01_executed.md` and the input Artifact. No filter settings, weights, test results or pilot results changed. No follow-up experiment or production filter was selected.
