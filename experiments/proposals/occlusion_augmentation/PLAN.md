# Occlusion augmentation — selected direction and future follow-up

Revision 4 · 2026-12-03 · Training authorized with synthetic and natural occlusions.

The user explicitly requested starting training with both sources, keeping the 27-frame context and the rest of the model unchanged (D41). The active preparation/training plan and live status are linked from the [roadmap](../../../ROADMAP.md). The previous discussion is preserved in [revision 3](plan_revisions/03_before_training_authorization.md).

The selected change uses actual frozen ViTPose responses to short synthetic image occlusions, mixed with every original training recording, including its existing natural occlusions. Preserve real detector scores and valid 3D targets. Natural visibility is not annotated; retained natural examples are not newly labeled data or a separately scored visibility subgroup. There is no new weighting or random coordinate offset. The rejected random-joint recipe remains disabled.

Keep E02's architecture, fresh initialization seed, batch 32, five complete shuffled epochs, unweighted coordinate MSE and warmup/cosine schedule. Prepare on the Mac, benchmark the mixed-input training and proceed automatically if it fits the agreed local runtime limit. Number E04 at training launch; preparation is tracked separately in W&B. Compare both models on original, matched-clean and image-occluded validation inputs. No test evaluation or cloud spending is scheduled.

The hypothesis is that real detector responses to occlusion teach useful downstream robustness. This is not established, and the model still cannot directly see an occluder. Fixed original crops isolate pose-estimator behavior; crop/detector failures remain outside this intervention. One fixed short burst per clip limits coverage. Review actual changed-window exposure, ordinary-input regressions, affected-joint/recovery errors and the personal demo before selecting another change.

## When to test longer context

Recommend holding 27 frames through the augmentation comparisons, then testing 81 as a distinct experiment before adding geometry by default. The case for moving it earlier is residual failures spanning most of the current context with reliable joint observations available just outside it. Do not wait for perfect occlusion handling. Use fresh models per context length, as previously agreed, and keep the chosen augmentation policy identical across the context comparison.

| Native rate | 27-frame span | 81-frame span |
| --- | ---: | ---: |
| 30 FPS (personal demo approximately) | 0.87 s | 2.67 s |
| 60 FPS | 0.43 s | 1.33 s |
| 120 FPS | 0.22 s | 0.67 s |

Spans are `(T−1)/FPS`; a frame's position within a window also affects how much reliable past/future context it has. The training release contains both 60 and 120 FPS clips. With fixed joint count, 81 frames yields nine times as many full-attention token pairs per window; total runtime and actual memory use must be measured. Do not silently change attention type at the same time. Thirteen training clips are shorter than 81 frames, so agree a short-clip/padding and exposure-comparison policy before that experiment; all validation clips are at least 81 frames. See [preflight.json](preflight.json) for inventory and frozen-source hashes.

Geometry, longer context and attention changes remain separate future experiments. No future number is assigned. Representative natural-visibility annotation remains a possible diagnostic follow-up, not a completed part of this training cache.
