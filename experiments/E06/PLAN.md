# Acceleration regularization — authorized preparation

The user authorized acceleration training on 2026-12-04 and reiterated starting when ready. Assign E06 only at the actual launch. This tests one small acceleration penalty while retaining the E05 recipe. E03 app playback is a separate review of cached outputs, not a new training experiment or an adopted filter.

## Hypothesis and risk

Add squared predicted acceleration to position MSE plus supervised velocity MSE. Acceleration uses the second adjacent difference of predicted positions multiplied by native FPS squared; only valid reference triples within each window contribute. This favors constant velocity and can suppress both jitter and real rapid changes. It is a soft smoothness prior, not a complete physical model. It does not change frozen 2D detections, add a head, interpolate targets, or impose limb constraints.

`L = L_position + 0.0009750743632734987 * L_velocity + lambda_a * mean(a_pred ** 2)`

The acceleration coefficient has units seconds^4. Set it once using training-only probes: 0.10 times the median ratio of the existing E05 objective gradient norm to acceleration-penalty gradient norm over 12 fixed training batches, evaluated at the frozen selected E05 checkpoint. Cap this coefficient so its gradient norm is at most 0.25 of the existing objective on each of three fresh-initialization probe batches. This is a conservative pilot heuristic, not an optimum. No optimizer steps, validation selection or test use during calibration. Store every probe and the final coefficient.

## Matched recipe

Fresh seed 42; 27 frames; 13 joints; width 128; 4 full-attention blocks; 4 heads; FFN expansion 4; learned joint/time embeddings; 799,363 parameters. Same E04 cached image-occlusion variants and original natural occlusions as E05. All stride-one windows shuffled without replacement each epoch. Batch 32, five epochs, 98,355 updates; AdamW peak 0.001, 1,000-update warmup and cosine decay to 0.00001, weight decay 0.01, gradient clip 1, float32. All labels and splits unchanged.

## Measurement and selection

Report original-input validation after every epoch, using unique frames after overlap stitching and native FPS. Retain every epoch checkpoint. Keep lowest validation position RMSE selection for direct E05 comparability; do not silently choose a new combined score. Final selected-checkpoint comparison is E05 versus this model on original, matched-clean and synthetically occluded validation inputs. No test evaluation.

Retain position, velocity and acceleration errors with means, SD, P95/P99, per-action and per-joint breakdowns; input-jump and fast-reference-motion subsets; signed speed bias, local peak timing and amplitude, and coverage. Add raw predicted acceleration/jerk magnitude, jerk error, and velocity-error spike-event frequency, duration and time fraction. Fit the spike threshold to E05's P99 velocity errors on one deterministic training clip per action only, then fix it across models/conditions. Raw smoothness is not accuracy. Reference acceleration/jerk can be dominated by existing label artifacts; no labels are removed or repaired.

Success requires reviewing continuity and motion fidelity together. Reduced jitter accompanied by flattened genuine peaks or worse pose errors is a tradeoff, not an automatic win; acceptable degradation is still a discussion. IMG_6066 has no reference 3D and is a later visual check, not a labeled accuracy metric.

## Readiness and operation

Test acceleration units, constant-velocity/accelerating trajectories, invalid support, gradients and spike-event accounting. Verify original position evaluation reproduction and exact checkpoint/optimizer resume on training clips. Benchmark 100 updates plus representative training-clip evaluation on this Mac; include final paired comparison and a 20% margin. Launch only within the 12-hour preference. Discard all probe/benchmark weights. Use caffeinate, periodic atomic checkpoints, immutable source/plan/config hashes and W&B artifacts/tables. Preserve raw outputs and personal media locally. No cloud spend.
