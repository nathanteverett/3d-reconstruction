# E08 continuation: five additional epochs

Authorized December 6, 2026: “run another 5 epochs today and choose the best for the final distribution,” followed by “Start the run now.” Assign the next experiment ID at launch; preserve the completed E08 run and current demo.

Continue E08 run `5d16a15b`, epoch 5, from its identical best/latest/epoch-5 checkpoint (SHA-256 `f195ed820e7818d6f0f485b0b49538d2c25bc7e5a463ebbfbcf7f86b22573e2d`). Restore model, AdamW moments/step counters and CPU/MPS RNG state. Continue epoch numbers 6–10 and updates 71,616–143,230, with 458,317 windows per epoch and 71,615 additional updates. Shuffling and augmentation use the new absolute epoch numbers.

Keep the 87-frame S→T→S→T model, width 128, four heads, batch 32, data, supplied split, eligibility, augmentation, normalization and all loss coefficients unchanged. The prior cosine schedule has finished: hold its terminal learning rate **0.00001** without warmup or restart. This conservative fine-tuning continuation is not a ten-epoch cosine schedule from scratch. This operational choice was stated to the user before launch.

Validate the same 1,152 clips / 293,584 frames after each additional epoch. Retain the epoch-5 winner at 47.598969433663825 mm; select a later checkpoint only for lower original-input unique-frame coordinate RMSE. Save every additional epoch. Final matched validation compares the selected candidate with original E08 across original, matched-clean and occluded conditions, including velocity, acceleration, jerk, SD, tails, spike events and fast-motion fidelity. Do not use test data or personal-video appearance for checkpoint selection.

Verify exact state transfer and interrupted-run continuation; benchmark restored training on the Mac before launch. Use W&B for a distinct continuation run linked to E08, source/data hashes, atomic checkpoints and sleep prevention. The existing 36-hour local operational guard applies to the additional phase only. No cloud compute. Keep app/distribution weights pinned to the previous E08 checkpoint until results are reviewed; no automatic promotion based solely on completion.
