# Proposal — motion supervision after E04

Status: discussion draft, not approved or implemented. Assign an experiment number only at an authorized launch.

Question: does adding reference-velocity supervision reduce erroneous jumps while preserving real athletic motion and position accuracy?

Proposed control: completed E04. Train a fresh model using its same initialization seed, 27-frame full-attention architecture, original/synthetic-occlusion input policy, five full epochs, batch 32 and optimizer schedule. Change only the training objective by adding a velocity term to the existing valid-target coordinate MSE. No fine-tuning, longer context, new head, filter, geometry penalty or extra training budget in this comparison.

For valid adjacent frames in one recording, derive predicted and reference velocities from their position differences divided by the native time interval. Compare those velocities; do not penalize movement merely for being large. The model continues to output positions. Never form a velocity pair across clips, gaps or invalid reference endpoints.

Why this candidate: the personal-video diagnostic shows both changing limb lengths and abrupt limb-direction changes. A fixed-length limb can still rotate abruptly. Supervised motion error directly addresses false changes while allowing reference fast movement. MixSTE's loss ablation provides precedent, not a prediction of our effect size or suitable loss weight ([Table 6](https://openaccess.thecvf.com/content/CVPR2022/papers/Zhang_MixSTE_Seq2seq_Mixed_Spatio-Temporal_Encoder_for_3D_Human_Pose_Estimation_CVPR_2022_paper.pdf)). Soft limb-length supervision remains a separate candidate for distorted geometry; it is not included by implication.

Resolve together before implementation/training:

- Velocity penalty: squared coordinate error versus a robust error, after inspecting derivative noise and discontinuities in training reference labels. Labels at 60 and 120 FPS need consistent physical units.
- Loss weight and how to set it from training-only scale/gradient checks. Position and velocity errors have different units; a coefficient copied from another paper is not justified.
- Success criteria and checkpoint policy: position-error tolerance, velocity/error-tail improvement, preservation of genuine fast motion and timing, and whether the existing best-position-validation checkpoint rule stays fixed.

Discussion update, 2026-12-04 — equation-of-motion residuals and fitted slopes:

- MSE is a residual penalty, not an alternative to an equation of motion. For a time interval, `r = predicted_position_next - predicted_position_now - reference_velocity * dt`; its squared norm is `dt^2` times the squared velocity error. Across different FPS, omitting time normalization changes weighting. If velocity is derived from the same two predicted positions, the corresponding consistency residual is identically zero and cannot reject jumps.
- Assuming constant velocity or acceleration supplies a motion prior, whose validity around athletic reversals and contact must be checked. Articulated force-based dynamics require an appropriate body/contact/force model and treatment of global root/camera motion; forces may be estimated rather than directly labeled. Our root-relative camera-coordinate outputs are not an inertial global trajectory. [PhysPT](https://openaccess.thecvf.com/content/CVPR2024/papers/Zhang_PhysPT_Physics-aware_Pretrained_Transformer_for_Estimating_Human_Dynamics_from_Monocular_CVPR_2024_paper.pdf) is a concrete example using body/contact models and Euler–Lagrange residuals. No such expansion is adopted here.
- Interpret the user's slope-interpolation suggestion as fitting a local position trajectory and differentiating it for velocity supervision; clarify if they instead mean input repair or another curve. A local polynomial derivative, such as a [Savitzky–Golay derivative](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.savgol_filter.html), is a candidate. Linear interpolation reproduces the interval finite difference. Exact interpolation through noisy samples does not itself denoise them; smoothing/robust fitting introduces additional choices.
- Wider or smoothed derivative operators can have blind spots: alternating position errors `+a, -a, +a, -a` have zero interior centered-difference error despite large adjacent-frame jumps. Filtering both predicted/reference trajectories before a motion loss can weaken sensitivity to the high-frequency failures we are investigating. Retain raw-output temporal evaluation. Fitting only reference trajectories while penalizing raw predicted interval changes is another candidate, but changes supervision and may suppress genuine reference fast motion; it needs label-noise and timing checks before adoption.

The derivative operator, reference smoothing policy, equation assumptions and loss weight all remain unresolved discussion choices. No trajectory fitting, filtering, physics module or training change has been implemented.

Proposed evaluation: the existing original and paired image-occlusion validation conditions, identical output coverage, position/velocity RMSE and SD/P95/P99, plus fixed jump events and reviewed fast-motion development cases. Treat IMG_6066 as development footage without reference 3D. Lower raw speed/acceleration alone is not success. Keep test evaluation separate from loss-weight or checkpoint tuning.

After agreement: benchmark the specific objective on the Mac, confirm the overnight budget, freeze the plan and sources in W&B, then launch one run. Review its result before selecting geometry or longer context.
