# E09, attempt 2: five additional epochs with a fresh cosine cycle

On December 6, the user accepted a fresh cosine cycle after challenging the initial constant-floor continuation. This replaces that attempt, which stopped safely at update 76,244. Preserve its source, checkpoint and W&B run `17d92bad`. Both attempts belong to E09; this is a new W&B run and source/config version.

Start from the original E08 epoch-5 checkpoint, run `5d16a15b`, SHA-256 `f195ed820e7818d6f0f485b0b49538d2c25bc7e5a463ebbfbcf7f86b22573e2d`. Restore model, AdamW moments/step counters and CPU/MPS RNG. The interrupted attempt contributes no weights or optimizer state. Continue absolute epochs 6–10 and updates 71,616–143,230: five full epochs, 458,317 windows per epoch and 71,615 additional updates.

The new cycle starts at 0.00001, ramps linearly to 0.0001 over the first 500 additional updates, then cosine-decays to 0.00001 on the final update. The ramp is included in the five epochs, adding no epochs or batches. The peak is one tenth of E08's original peak. A 500-update ramp is a short transition (0.70% of the continuation budget), not a separately established optimum. Absolute update numbers determine the schedule after any interruption; resuming must not restart the ramp.

Keep architecture, 87-frame context, four S→T→S→T blocks, width 128, four heads, batch 32, data/split versions, full-window eligibility, augmentation, normalization, loss coefficients and diagnostic thresholds fixed. No new detector inference, cloud training, weighting or test-set evaluation.

Validate the same 1,152 clips / 293,584 frames after each additional epoch. Keep original E08 epoch 5 eligible at 47.598969433663825 mm; select only by lowest original-input unique-frame coordinate RMSE. Save every additional epoch. The final six-condition comparison includes position, velocity, SD/tails, acceleration, jerk, spikes, fast-motion speed and timing. Smoothness alone is not accuracy. The app keeps its original E08 model until the results are reviewed.

Before launch, verify exact state transfer, schedule endpoints/continuation, GPU checkpoint replay and a finite peak-rate training probe; benchmark the new source/config on the Mac. Temporary verification/benchmark weights are discarded. Log distinct W&B input/result artifacts linked to original E08 and the interrupted E09 plan. Use atomic checkpoints and sleep prevention. Retain the 36-hour operational guard for this attempt. Expected runtime remains roughly one day, not two complete training runs.
