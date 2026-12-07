# Wrong-coordinate burst augmentation

Revision 2 · 2026-12-03 · Superseded before benchmark/training; no experiment ID assigned.

After reviewing the actual augmentation previews, the user rejected indiscriminate random-joint shifts and requested augmentation targeted to occluded joints. The pending Mac benchmark was rejected by automatic approval review for using the superseded recipe; it did not start. No training run or W&B experiment was launched. `train.py` explicitly blocks this configuration. The original candidate is preserved below for provenance, not as an authorized run plan.

## Question and fixed comparison

Does training with brief, coherent errors in one 2D body joint improve reconstruction robustness while retaining ordinary validation accuracy? Compare a fresh augmented-training model with the completed E02 baseline. This is the first joint-augmentation experiment; image occlusion, geometry penalties and longer context remain separate later comparisons. Assign E04 at launch, not during preparation.

Keep the E02 architecture, input/target definitions, initialization seed, full-data split and training budget: 13 points, 27 frames, four full-attention blocks, width 128, four heads, learned joint/time embeddings, shared Cartesian regression head, unweighted valid-target coordinate MSE. Batch 32, five shuffled full epochs without replacement (98,355 updates), AdamW, peak LR 0.001, weight decay 0.01, 1,000-update warmup then cosine to 0.00001, gradient norm limit 1, float32 on the Mac. Use fresh weights; do not fine-tune E02. No additional epochs or duplicated windows.

## Augmentation, fixed before training

Independently select 25% of training windows. In a selected window choose one of the twelve body joints uniformly (head excluded), then apply one constant 2D displacement during a contiguous 50–150 ms interval, rounded to the native frame rate. Choose direction uniformly and magnitude uniformly between 0.25 and 0.75 times the window's median detected shoulder-midpoint-to-hip-midpoint distance. The interval may touch a window edge. A degenerate torso scale skips the event and is counted. Do not clip coordinates to image bounds.

The same offset persists throughout the interval, producing intentional onset/recovery jumps rather than independent frame noise. Keep the original confidence score and all valid 3D targets unchanged; no visibility flag, missing token, synthetic certainty, temporal filter or geometric penalty. This deliberately tests robustness when a wrong observation retains its original detector score. Already erroneous observations may occasionally move closer to the target; augmentation never consults targets to force an error.

Magnitude rationale: a descriptive probe of four locally available training views (three recording groups, 912 frames) found body-joint projected-reference residual P95 approximately 0.25 torso lengths and P99 approximately 0.52. These include reference/camera/correspondence errors and are not a calibrated or representative detector-noise distribution. The upper bound 0.75, 25% selection and 50–150 ms duration are declared engineering pilot settings. No claim is made that they reproduce the frequency or full diversity of actual occlusions. No validation/test errors were used to estimate them. Preview examples are local-only in `cache/augmentation_preview.png`; `results/training_residual_probe.json` retains aggregate evidence.

An independent deterministic seed keyed by epoch and global window identity makes augmentation independent of batching, model/shuffle random state and interruption/resumption. Original cached arrays are immutable. Keep a substantial unaltered mixture (75% expected windows) so the training task continues to include ordinary detector inputs.

## Evaluation and acceptance evidence

Validate on all 1,154 original validation clips after each full epoch using E02's complete stride-one overlap averaging. Select the checkpoint with lowest ordinary validation coordinate RMSE, exactly as E02. No final test evaluation during augmentation development.

After training, run a paired four-condition comparison over all 293,753 validation frames: E02/original, E02/corrupted, augmented-model/original, augmented-model/corrupted. Generate exactly one short burst per full validation clip, using an independent fixed seed and the same joint/magnitude/duration distribution. Both models receive identical corrupted arrays, generated once before window extraction. Do not independently corrupt overlapping evaluation windows. Save resumable per-clip outputs privately and verify complete coverage, unchanged targets, E02 control RMSE reproduction and selected-model clean RMSE reproduction.

Report overall position/velocity coordinate RMSE, Euclidean-error mean/SD/P95/P99, affected-joint, unaffected-joint and 0.20 s recovery metrics, movement/joint/recording-group breakdowns. Velocity uses native FPS and valid adjacent labels. Paired frame metrics are descriptive, not independent-sample significance tests. Improvements on synthetic errors do not establish real-occlusion robustness; review personal footage qualitatively afterward. Do not adopt changes automatically on one positive metric or add image occlusion before reviewing this run.

## Verification, runtime and records

Before launch: verify augmentation leaves targets/confidence/original inputs unchanged, produces the intended single-joint contiguous interval, reproduces on resume and leaves the baseline exact at probability zero; inspect previews; verify frozen source/cache identities; benchmark the actual augmented recipe on this Mac. Fit the established 8–12-hour preference, including validation/comparison allowance. Benchmark weights are discarded.

Use the existing W&B account/project, a new E04 run and separate versioned plan/config/source/checkpoint/results Artifacts. Keep raw footage, coordinates, clip identities and local previews off W&B. Record augmentation counts and skipped events. Save model/optimizer/position checkpoints every 1,000 updates and at epoch boundaries; cache completed final-comparison clips. Preserve this executed plan after launch, appending outcomes through a later revision. Cloud spend is $0. The run does not depend on this conversation remaining open.
