# E06 follow-up — IMG_6066 comparison with E05

Authorized 2026-12-04: run E06 on IMG_6066 and compare its smoothness side by side with E05. This is a frozen-checkpoint demonstration, not a new numbered training experiment.

- Compare validation-selected E05 epoch 3 and E06 epoch 4. Verify completion, checkpoint/source hashes and original video/cache identity.
- Both receive the identical 898-frame cached original 2D coordinate/confidence stream. Keep 27-frame windows, all-window uniform averaging and original timestamps. No detector rerun, input/output filter, interpolation or hidden joints.
- Recompute E05 and verify agreement with its previously saved demo. Preserve all earlier media and experiment code.
- Render the full video with original 2D input and both reconstructions on shared fixed axes. Include clearly labeled movement plots, not accuracy. Also render the ending from 24 s at half speed, retaining each frame.
- Keep fixed wrist events 744→745 and 756→757 and ankle event 895→896. Save full-precision displacements and whole-clip step, velocity, acceleration and jerk magnitude summaries. IMG_6066 has no 3D ground truth; reduced movement alone cannot establish improved accuracy or motion fidelity.
- Personal footage, poses, exported videos and all derived diagnostics remain local. Automatic approval review rejected exporting personal-video diagnostics to W&B; the safe alternative does not perform any upload or network call. The local plan/code hashes and saved tables preserve this follow-up record.
- Fully decode exports and verify frame counts/FPS; inspect actual encoded frames. Record the follow-up in ROADMAP.md. Choosing the next overnight training experiment remains a discussion informed by this review and local feasibility timings.
