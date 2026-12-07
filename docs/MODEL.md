# E08 model notes

E08 is the model selected for the Motion Study demo. It was trained from scratch, with the 2D frontend frozen. This document describes the existing model, not a new experiment.

## Identity

| Item | Value |
| --- | --- |
| Experiment / W&B run | E08 / `5d16a15b` |
| Selected checkpoint | Epoch 5, minimum validation coordinate RMSE |
| Training checkpoint SHA-256 | `f195ed820e7818d6f0f485b0b49538d2c25bc7e5a463ebbfbcf7f86b22573e2d` |
| Compact inference checkpoint SHA-256 | `c8db41faf9a572551514c0eabc5d2fa37f150785cf4baabe6229fc072bad409b` |
| Context | 87 complete frames; bidirectional, no causal mask |
| Blocks | Spatial → temporal → spatial → temporal |
| Width / heads / feedforward expansion | 128 / 4 / 4 |
| Parameters | 807,043 |
| Input per joint | Normalized 2D x, y and detector confidence |
| Output per joint | Root-relative camera-frame 3D position, metres |
| Joints | Head (ear midpoint); left/right shoulder, elbow, wrist, hip, knee, ankle |
| Inference | Uniform average over all complete overlapping windows |

The trained coordinate convention is x right, y down, z away from camera. The app rotates the y/z axes for its motion-file convention: x right, y up, z toward camera. The hip midpoint defines the root. Learned time embeddings have 87 entries; this adapter does not extend or interpolate that table.

E08 is the default model. The local demo includes a compact inference checkpoint with tensors identical to the selected training checkpoint, without optimizer state or dataset metadata. Setup finds it automatically and verifies its identity before loading; no model/path input is part of normal installation. The code-only source archive excludes weights. Advanced adapters can still be configured explicitly, and the full research checkout can reuse its existing checkpoint in place.

## Training and evaluation

Training used the supplied AthletePose3D release split, five shuffled full-data epochs, batch 32, AdamW, a 1,000-update linear warmup and cosine learning-rate decay. The losses were position MSE, supervised adjacent-frame velocity MSE, and predicted acceleration-magnitude MSE. The fixed coefficients and detailed provenance remain in the full research checkout's E08 configuration and plan.

Augmentation included the 2D estimator's actual response to synthetic image occlusions, alongside original detections that contain natural occlusion failures. The latter are not verified visibility annotations. Training used no learned covariance head or hard kinematic constraints.

The final E07/E08 comparison used the same 1,152 validation clips / 293,584 frames in six conditions. Clips shorter than 87 frames were ineligible. Epoch 5 was selected by validation coordinate RMSE; E08 has not been evaluated on the test split. The 27→87 context change also changes window counts, frame exposure and overlap averaging, so it is not a pure isolation of additional temporal evidence.

| Original-input validation metric | E08 |
| --- | ---: |
| Position coordinate RMSE | 47.5990 mm |
| Mean joint position error | 56.6275 mm |
| Position-error SD | 59.9192 mm |
| Position-error P99 | 266.2447 mm |
| Velocity coordinate RMSE | 642.2379 mm/s |
| Mean joint velocity error | 391.2123 mm/s |
| Velocity-error SD | 1,041.3268 mm/s |
| Velocity-error P99 | 2,006.5923 mm/s |
| Jerk-error P99 | 8,904,986 mm/s³ |

Coordinate RMSE aggregates squared errors across x/y/z components. Mean joint position error averages Euclidean joint-position error; it is not the same statistic. The position/velocity SD and percentiles describe Euclidean joint-error distributions. Velocities use adjacent valid frames divided by native elapsed time. Velocity-error P99 compares against reference velocity and is not a direct measurement of visible jitter.

E08 improved coordinate RMSE and several tails versus matched E07, but mean joint position error and jerk tails worsened slightly. Occlusion findings were mixed. One seed and the supplied release split do not establish unseen-athlete generalization or superiority to published methods. No personal demonstration video has reference 3D accuracy.

## Final model selection, December 7, 2026

E09 continued E08 for five additional epochs with a fresh cosine cycle: a 500-update ramp from 0.00001 to 0.0001, then decay to 0.00001 within the five-epoch budget. Architecture, data, augmentation and loss coefficients stayed fixed. None of epochs 6–10 improved the selection metric. The best added checkpoint, epoch 9, scored 47.7045 mm validation coordinate RMSE versus E08 epoch 5's 47.5990 mm. Original E08 remains the final demo model; its weights and recorded metrics are unchanged.

Training error decreased, while held-out position/velocity accuracy did not improve. Some jerk-tail diagnostics improved modestly, so this is a mixed secondary result rather than proof that all further training is useless. This closes the current experiment series; longer context, depth and other ideas remain optional future research. [E09 run](https://forge.coreweave.com/wandb/nathanteverett/3d-reconstruction/runs/7201bd88).

## Display and agent boundaries

The optional **Smooth overlay** control changes only the rendered 2D drawing and uses both earlier and later frames. It is not another trained model, does not alter E08 input or output, and does not change exported joint positions or the data supplied to an agent. A smoother drawing is not evidence of improved reconstruction accuracy.

The model does not provide global trajectory, floor contact, forces or calibrated uncertainty. The app's agent tools expose the saved motion data and can move the player to moments of interest. They do not add measurements missing from the model.

[E08 run](https://forge.coreweave.com/wandb/nathanteverett/3d-reconstruction/runs/5d16a15b) · [Full research history](https://github.com/nathanteverett/3d-reconstruction)
