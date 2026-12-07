# E09: five additional epochs from E08

**Completed December 7, 2026:** none of the five additional epochs improved validation coordinate RMSE. E08 epoch 5 remains the final model. See the [review](REVIEW.md) and [epoch comparison](attempts/cosine_restart/results/epoch_comparison.csv).

The completed attempt is **[cosine_restart](attempts/cosine_restart/PLAN.md)**. See `current_attempt.json` for its run location. It resumed original E08 epoch 5, ramped from 0.00001 to 0.0001 over 500 updates, then cosine-decayed to 0.00001 through epoch 10. The ramp was included in the five additional epochs.

The root-level `train.py`, `config.json`, `PLAN.md`, `training_run.json` and `runs/17d92bad` belong to the **interrupted fixed-rate attempt**. They are preserved as executed and must not be mistaken for the current schedule. That run stopped at update 76,244 with its checkpoint saved. It completed no new full epoch or validation. Its weights are not used by the cosine attempt.

Both attempts retain the same E09 research question: whether further training improves the validation-selected E08 model. They have separate W&B runs and source/config artifacts. Original E08 epoch 5 won the comparison; app/distribution weights remain unchanged.
