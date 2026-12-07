# E04 follow-up — personal-video comparison

Authorized 2026-12-03: after E04 finishes, run its selected checkpoint on IMG_6066 and show it beside E02 to inspect the known jumps. This is evaluation within E04, not a new experiment or training run.

- Wait for all five epochs, validation selection and the existing paired-validation job to finish successfully before using the GPU.
- Use the E04 checkpoint selected by original-input validation RMSE, and frozen E02 epoch 5. Verify the original video, cached detector outputs, checkpoints and model source.
- Both models receive the identical original 898-frame coordinate/confidence stream. Keep 27-frame windows, all overlapping-window averaging, normalization and timestamps unchanged. Add no input repair, output smoothing, joint hiding or confidence edits.
- Recompute E02 on those inputs and verify agreement with the saved personal reconstruction before comparing E04.
- Render every source frame: source video with the common 2D detections, E02 3D and E04 3D side by side. Use identical fixed 3D axes and cameras. Also export a half-speed replay from 24 seconds to the end, preserving every frame.
- Show motion diagnostics and the previously inspected frame pairs 744→745, 756→757 and 895→896. These are fixed development events selected before seeing E04 predictions. Predicted displacement, velocity and acceleration are not accuracy without reference 3D; less movement alone does not establish improvement.
- Preserve footage, poses, charts and rendered media locally. W&B receives source/plan, hashes, aggregate motion diagnostics and model-artifact references only. No personal media upload.
- Fully decode both rendered videos; verify frame counts, timing, checkpoint identity and shared inputs. Record a brief result and update the roadmap after review.

The follow-up is a separate process so the executed training source and its hashes remain unchanged. No scheduled automation or additional model training is required.
