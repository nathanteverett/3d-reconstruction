# E11 model notes

E11 epoch 5 is the selected Motion Study demo model as of December 8, 2026. The user chose it in a blinded validation comparison of E07, E08, E11 and E12. E11 was trained from scratch on Modal with the 2D frontend frozen. The historical E07/E08 test results below do not apply to E11.

## Identity

| Item | Value |
| --- | --- |
| Experiment / run ID | E11 / `6a2c7828` |
| Selected checkpoint | Epoch 5, minimum validation coordinate RMSE |
| Training checkpoint SHA-256 | `7677b1ee73f0622560832aa0b5ad5e0ab48e3861bf3a02f717ad8a3afd0c39b9` |
| Compact inference checkpoint SHA-256 | `e3f41e16284f212d77b5e0de13384966128377bf36645d848ca83c89da9e429e` |
| Context | 87 complete frames; bidirectional, no causal mask |
| Blocks | Spatial → temporal → spatial → temporal |
| Width / heads / feedforward expansion | 128 / 4 / 4 |
| Parameters | 807,043 |
| Input per joint | Normalized 2D x, y and detector confidence |
| Output per joint | Root-relative camera-frame 3D position, metres |
| Joints | Head (ear midpoint); left/right shoulder, elbow, wrist, hip, knee, ankle |
| Inference | Uniform average over all complete overlapping windows |

The trained coordinate convention is x right, y down, z away from camera. The app rotates the y/z axes for its motion-file convention: x right, y up, z toward camera. The hip midpoint defines the root. Learned time embeddings have 87 entries; this adapter does not extend or interpolate that table.

The local demo includes E11 inference tensors identical to the selected training checkpoint, without optimizer state or dataset metadata. Setup selects and verifies them automatically and migrates the previous E08 default. Explicit custom model settings remain supported. The code-only source archive excludes weights.

## Training and evaluation

E11 retains E08's architecture, original cached ViTPose-B detections, supplied AthletePose3D split, five full shuffled epochs, batch 32, AdamW, 1,000-update linear warmup and cosine decay. Losses are position MSE, supervised adjacent-frame velocity MSE and a predicted acceleration-magnitude penalty. E11 removes synthetic image-occlusion substitutions; natural detection failures remain. It has no verified visibility labels, covariance head or hard kinematic constraints.

| Original-input validation metric | E08, synthetic augmentation | E11, no synthetic augmentation |
| --- | ---: | ---: |
| Position coordinate RMSE | 47.5990 mm | 47.0931 mm |
| Mean joint position error | 56.6275 mm | 56.0027 mm |
| Position-error SD | 59.9192 mm | 59.3040 mm |
| Position-error P99 | 266.2447 mm | 268.0314 mm |
| Velocity coordinate RMSE | 642.2379 mm/s | 641.2083 mm/s |
| Velocity-error SD | 1,041.3268 mm/s | 1,040.1344 mm/s |
| Velocity-error P99 | 2,006.5923 mm/s | 1,997.2872 mm/s |
| Velocity-error spikes | 19.7777 / joint-minute | 19.4551 / joint-minute |
| Shared 12-body-joint PA-MPJPE | 32.7124 mm | 32.7124 mm |
| Shared 12-body-joint action-macro MPJPE | 46.0736 mm | 45.6005 mm |

Both columns cover the same 1,152 validation clips / 293,584 frames. Primary position and temporal metrics use 13 joints. The last two rows use the 12 body joints, with explicit hip recentering; PA-MPJPE additionally applies rigid similarity alignment. Action-macro MPJPE gives each action equal weight. These are different protocols and should not be mixed.

Coordinate RMSE aggregates squared x/y/z component errors. Mean joint error, SD and percentiles describe Euclidean joint-error distributions. Velocities use adjacent valid frames divided by native elapsed time. Velocity-error P99 is not a direct measurement of visible jitter.

E11 improves validation coordinate RMSE by 1.06% in this single-seed comparison, with a slightly worse position-error P99. E08 used MPS and E11 used CUDA, so augmentation is not the only implementation difference. E12's 27-frame no-augmentation result was mixed. These results do not establish unseen-athlete robustness or superiority to published methods. No E11 test evaluation has been run, and personal-video demos have no reference 3D.

[Selected E11 run and artifacts](https://forge.coreweave.com/wandb/nathanteverett/3d-reconstruction/runs/6a2c7828). E13 is a separate research comparison with official TCPFormer; its weights are not part of the app.

## Final model selection, December 7, 2026

E09 continued E08 for five additional epochs with a fresh cosine cycle: a 500-update ramp from 0.00001 to 0.0001, then decay to 0.00001 within the five-epoch budget. Architecture, data, augmentation and loss coefficients stayed fixed. None of epochs 6–10 improved the selection metric. The best added checkpoint, epoch 9, scored 47.7045 mm validation coordinate RMSE versus E08 epoch 5's 47.5990 mm. E08 was retained for the December 7 demo. Its historical weights and recorded metrics are unchanged.

Training error decreased, while held-out position/velocity accuracy did not improve. Some jerk-tail diagnostics improved modestly, so this is a mixed secondary result rather than proof that all further training is useless. That closed the initial experiment series; the December 8 no-augmentation comparison is recorded above.

## Final test evaluation, December 7, 2026

The frozen E08 epoch-5 model scored **48.4922 mm position coordinate RMSE** and **51.6854 mm mean joint position error** on **1,142 supplied test clips / 279,578 frames**. Two clips (84 and 86 frames; 170 frames total) were excluded by the pre-existing 87-frame no-padding rule. All 181,366 full windows were averaged uniformly before scoring each frame once. Input detections, weights, masks and diagnostic thresholds were unchanged; no augmentation, filtering, test-based model selection or tuning was performed.

The validation and test columns describe different partitions. E08 was evaluated first; the subsequently authorized E07 comparison uses the same test clips and is reported below. E02/E04 test reports include the two additional short clips, so their full-test scores are not direct matched comparisons. Earlier E02/E04 work examined this test partition: this is E08's first evaluation, not an assertion that the test was untouched throughout the entire project. Supplied-split independence and label-quality limitations still apply.

The full evaluation also recorded position/velocity SD and tails, acceleration/jerk diagnostics, velocity-error spikes, fast-motion timing/amplitude, and movement/joint/recording breakdowns. These are historical E08 results; E11 has not been evaluated on the test split.

## Matched E07/E08 test comparison, December 7, 2026

Frozen E07 epoch 5 scored **50.8674 mm position coordinate RMSE** versus E08's **48.4922 mm** on the same **1,142 test clips / 279,578 frames**. E08 minus E07 is **-4.67%** for this metric. Both checkpoints were selected on validation before testing.

| Matched test metric | E07: 27 frames | E08: 87 frames |
| --- | ---: | ---: |
| Position coordinate RMSE | 50.8674 mm | 48.4922 mm |
| Mean joint position error | 53.9780 mm | 51.6854 mm |
| Position-error SD | 69.6336 mm | 66.2051 mm |
| Position-error P95 | 153.6625 mm | 144.0434 mm |
| Position-error P99 | 324.8173 mm | 300.3387 mm |
| Velocity coordinate RMSE | 680.8972 mm/s | 674.2702 mm/s |
| Mean joint velocity error | 463.1692 mm/s | 442.3026 mm/s |
| Velocity-error SD | 1,084.5909 mm/s | 1,080.8744 mm/s |
| Velocity-error P95 | 1,331.3541 mm/s | 1,266.7186 mm/s |
| Velocity-error P99 | 2,475.1280 mm/s | 2,380.3185 mm/s |
| Acceleration-error P99 | 116,649.4225 mm/s² | 115,773.9949 mm/s² |
| Jerk-error P99 | 10,934,347.7258 mm/s³ | 11,044,719.5656 mm/s³ |
| Velocity-error spikes | 34.1484 per joint-minute | 30.6980 per joint-minute |
| Spike-duration P95 | 0.1333 s | 0.1333 s |
| Fast-motion signed speed bias | -454.0767 mm/s | -437.4937 mm/s |
| Local peak absolute timing difference | 0.0261 s | 0.0263 s |
| Local peak speed ratio | 0.9665  | 0.9649  |

Two clips (84 and 86 frames) are excluded only to match E08 coverage; E07 can process them. All input/target fingerprints and diagnostic thresholds match. E07 uses 249,886 complete windows; the existing E08 result uses 181,366. Every source frame is scored once after each model's overlap averaging. E08 inference was not repeated. These models also differ in training exposure and overlap patterns, so this is not an isolated causal estimate of context length.

SD/P95/P99 describe Euclidean error distributions. Derivative tails can include reference-label artifacts. Lower predicted motion magnitude alone is not success; signed speed bias targets zero and peak speed ratio targets one. The app retained E08 at that time. The later E11 promotion used validation results, not this test comparison.

## Display and agent boundaries

The optional **Smooth overlay** control changes only the rendered 2D drawing and uses both earlier and later frames. It is not another trained model, does not alter model input or output, and does not change exported joint positions or the data supplied to an agent. A smoother drawing is not evidence of improved reconstruction accuracy.

The model does not provide global trajectory, floor contact, forces or calibrated uncertainty. The app's agent tools expose the saved motion data and can move the player to moments of interest. They do not add measurements missing from the model.

[Research progression (E01–E09)](RESEARCH.md) · [Repository](https://github.com/nathanteverett/3d-reconstruction)
