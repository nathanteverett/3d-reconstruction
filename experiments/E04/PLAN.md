# Image-occlusion training — executed plan

User authorization (2026-12-03): train with synthetic and natural occlusions; keep 27 frames and the rest of the model unchanged. Assign E04 when 3D training launches. The earlier random-coordinate proposal was rejected and remains disabled.

## Single changed factor

Retain every original training recording, including its existing natural occlusions. Add a cached image-occluded variant using the same frozen ViTPose-B and original person crops. Natural visibility is not annotated: no confidence threshold is presented as an occlusion label, and no special sampling or loss weighting is added.

One deterministic intervention per clip covers a valid projected body joint with a gray square, side 0.7 projected torso lengths, for 0.1–0.3 seconds at native frame rate. The patch follows that joint. Use actual detector coordinates and scores for all 13 joints in changed frames; do not invent coordinates, replace scores with an oracle flag, or change 3D targets. Head is not a selected target, but other landmarks can also be covered. All variants stay in their original split. These are synthetic appearances on existing motions, not additional independent motions.

Each training window chooses the occluded variant with probability 0.5, deterministically keyed by seed, epoch and window. Only windows overlapping the clip's intervention change. Therefore fewer than half of all windows actually change; record the realized affected-window and frame exposure. Other windows, and windows choosing the original variant, retain all original inputs. One fixed intervention per view is a bounded first test, not exhaustive occlusion coverage.

## Matched model and optimization

Fresh seed-42 model; 27 frames, 13 joints, width 128, four heads, four full-attention blocks, feedforward expansion 4, learned joint/time embeddings and shared XYZ readout. Unweighted valid-target coordinate MSE. Batch 32; five shuffled full epochs without replacement; 98,355 updates; AdamW, peak LR 0.001, 1,000-update linear warmup, cosine to 0.00001, weight decay 0.01 and gradient clipping 1. No filter, geometric penalty, extra head, visibility input or longer context.

Freeze E02 source, checkpoint, data split and original cache. Benchmark the actual mixed-input training locally before launch; discard benchmark weights. Prepare on the Mac and use the Mac for training if the measured training plus evaluation projection, with 20% margin, is below 12 hours. Preparation is measured separately. Checkpoint every 1,000 updates and at epoch boundaries. Resume preserves ordering, augmentation selections, optimizer and RNG state.

## Evaluation and provenance

Select the checkpoint using unchanged full validation coordinate RMSE after each epoch. No test use. Then compare E02 and the selected model on three identical validation conditions: original cached inputs, clean Mac reruns within the intervention interval, and actual image-occluded Mac outputs. The matched clean arm separates backend numerical differences from the intervention. Validation interventions have an independent seed and never enter training.

Report position and native-time velocity RMSE, Euclidean-error SD/P95/P99, targeted/covered/uncovered/recovery regions, movements and joints. Reproduce E02's 50.121564 mm original-input validation RMSE and the selected checkpoint's epoch result. Natural-occlusion performance cannot be isolated without reviewed visibility labels: original validation measures overall real-data performance. Personal-video review remains qualitative and follows training.

W&B receives the executed plan, configuration, code, aggregate metrics, hashes and checkpoint. Original footage, detector arrays, local source identities and per-frame comparison caches stay local. Hash-check caches and resumptions. Log preparation separately from training, and never report queued training as running.

## Interpretation

This tests one occluder style, duration range and exposure level. Fixed crops isolate pose-estimation failures; it does not train recovery from person-detector/crop failures. Compare improved occlusion robustness against any degradation on ordinary inputs. Validation is already a development set; no claim of unseen-athlete or final test improvement follows. Review results before selecting longer context or geometry.
