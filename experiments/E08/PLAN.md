# 87-frame context — authorized preparation

The user explicitly selected **87 frames** and requested starting the run on 2026-12-05, accepting a day-long local run. Assign E08 only when launching. This replaces the earlier 54/81-frame proposals for this experiment and the usual overnight preference for this run.

## Question and controls

Does more temporal evidence reduce reconstruction errors and brief jumps? Train a fresh 87-frame model using E07's four **S→T→S→T** blocks, width 128, four heads, FFN expansion 4, 13 joints, bidirectional attention, learned joint/time encodings and shared XYZ head. Initialize the new 87-entry time table from scratch; no checkpoint transfer or interpolation. Parameter count is 807,043 versus E07's 799,363; the difference is the longer time table. Keep the frozen 2D cache, original inputs and cached actual image-occlusion responses.

Five full shuffled epochs without replacement; batch 32, seed 42, float32, no dropout, AdamW, learning rate 0.001, 1,000 warmup updates then cosine to 0.00001, weight decay 0.01 and gradient clipping 1. Keep position MSE plus supervised velocity MSE coefficient **0.0009750743632734987 s²** and predicted-acceleration MSE coefficient **1.4434508669045603e-7 s⁴**. Copy calibration evidence and diagnostic thresholds unchanged from E07; no retuning.

## Fixed-window eligibility and exposure

Retain the existing no-padding, within-recording full-window approach. Eligibility is determined only by observed clip length, before training or candidate results. Sixteen of 2,856 training clips (1,163 frames) are shorter than 87 and contribute no windows; retain **2,840 clips / 702,557 frames / 458,317 stride-one windows per epoch**. Five epochs contain **71,615 updates / 2,291,585 windows**. List all excluded clip identities in results/coverage.json; do not change source files, labels or supplied partitions.

Two of 1,154 validation clips contain only 84/85 frames. Compare both E07 and this model on the same **1,152 eligible clips / 293,584 frames**, with 194,512 candidate windows. Derive the E07 common-set position reference from verified saved predictions, then reproduce it with independent control inference at final comparison. E07's previously reported full-validation score is not the matched reference. No test evaluation. This eligibility policy is an implementation consequence of fixed 87-frame windows, recorded explicitly rather than silently padding or dropping failed predictions.

Five epochs do not match optimization counts or total frame exposures to E07. More overlap predictions also affect uniform averaging. Report these differences; this is a practical context comparison, not a pure causal isolation of temporal evidence versus averaging. Do not claim matched training exposure or identical parameter count. More depth, altered sampling/stride, extra loss terms and a new stitching method are outside this run.

## Evaluation and operation

Validate original inputs after each epoch and select the lowest unique-frame coordinate RMSE. Save all five epoch checkpoints. Final six-condition comparison: 27-frame E07 versus 87-frame model, each on original, matched-clean and occluded inputs. Construct the baseline with its own saved 27-frame config. Retain SD, tails, position/velocity/acceleration/jerk errors, spike rates/durations, fast-motion speed bias and peak amplitude/timing, and action/joint/region coverage. Lower motion magnitude alone is not success. Keep personal-video data and diagnostics local and outside these artifacts.

Before launch: verify length boundaries, independent baseline configuration, full cache hashes, matching metric paths, exact checkpoint/optimizer continuation, finite 87-frame updates, and a 100-update Mac benchmark including evaluation. Discard verification weights. An operational 36-hour guard allows the authorized day-long run with timing variation; it does not add epochs. If the measured projection plus 20% exceeds that guard, discuss rather than starting an unbounded job. Use caffeinate, atomic checkpoints every 1,000 updates and on graceful interruption, and W&B source/config/provenance and result artifacts. No cloud spending.
