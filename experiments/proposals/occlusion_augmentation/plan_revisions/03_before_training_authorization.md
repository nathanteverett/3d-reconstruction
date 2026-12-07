# Occlusion and joint-augmentation comparisons

Revision 3 · 2026-12-03 · Both synthetic and natural occlusion sources selected.

The user requested running occlusion and joint augmentation before introducing a geometric penalty. Run one experiment at a time, review its results, then make the next comparison concrete. Assign an experiment ID only when a run launches. This document is preparation, not a claim that training has started.

## Current direction: occlusion-targeted augmentation

The user rejected the random-joint burst preview as too indiscriminate. The prepared candidate is disabled and was never benchmarked or trained. No experiment ID or W&B run was created. The request is to tie augmentation to occluded joints. The user subsequently chose both synthetic image occlusions and naturally occluded examples (D40).

Recommended next design: cover a joint or limb region in a training image and rerun the actual frozen frontend, preserving the 3D target. This produces occlusion-induced detector responses, not arbitrary coordinate displacements. Synthetic occlusion placement is known for analysis; do not feed it as an oracle inference-time visibility flag. The detector may change uncovered landmarks as well, so inspect collateral effects. Crop isolation versus full detector rerun, occluder appearance/size/motion/duration and clean mixture remain to be discussed before implementation.

If the intent is to modify only joints already naturally occluded, establish visibility through trustworthy annotation or reviewed examples; neither cache validity nor raw confidence reliably supplies it. No geometric penalty or context change is introduced.

## Superseded first candidate: joint-input augmentation

Recommend starting with cached joint inputs because this avoids repeating expensive 2D extraction. The pending question is whether the first run should use wrong-coordinate bursts, explicitly missing joints, or a fixed mixture. Wrong-coordinate bursts are recommended because the frontend continues returning coordinates through the inspected occlusion. A missing-joint representation or oracle visibility flag must not be silently introduced.

Retain the existing 13-point, 27-frame, width-128, four-block full-attention model and coordinate MSE. Proposed matched recipe: a fresh model using the E02 initialization seed, batch 32, five full shuffled epochs, 1,000-update warmup followed by cosine decay from 0.001 to 0.00001, and the same optimizer and unweighted objective. Augment inputs on the fly without adding epochs/windows or replacing 3D targets. Confidence treatment depends on the selected corruption; do not synthesize high certainty for missing observations or provide a correctness flag unavailable at deployment. Keep original caches, source and E02 checkpoint immutable.

Before implementation/training, freeze the selected corruption's joint scope, magnitude, interval duration in seconds, probability, confidence handling and clean-example proportion. Use observed training/development detector behavior to motivate these settings; explain any engineering assumptions. Preview a few altered training examples. Independently seeded augmentation should not change model initialization or epoch ordering, and must reproduce on resume.

Match E02's validation coverage and overlap averaging. Proposed checkpoint selection remains lowest ordinary full-validation coordinate RMSE. Also compare the baseline and selected checkpoint on identical, fixed validation corruptions, applied once to each complete clip before overlapping-window inference. Keep corruption seeds/configuration independent from training and report errors on affected joints, unaffected joints, recovery intervals, per-movement breakdowns, position/velocity errors and tails. Synthetic challenge success alone does not demonstrate real-occlusion recovery. The already-inspected personal video is qualitative development evidence. Do not repeatedly consult the final test set while selecting augmentation policies.

## Second comparison: image occlusion

After reviewing the first result, define the image-occlusion comparison. Overlay a bounded synthetic occluder on training video and rerun the frozen pose frontend, keeping 3D targets unchanged. Occluder appearance, size, motion, duration, cached sample coverage and clean mixture need a concrete plan. Discuss whether to hold person crops fixed to isolate the pose estimator or include detector/crop failures; these answer different questions. Compare clean and occluded inference under the same backend/model versions so CUDA-versus-Mac differences are not attributed to occlusion. Begin with a local preview/benchmark before estimating a larger extraction budget. No bulk image extraction or cloud spend is launched by this preparation.

Prefer a separate controlled augmentation arm over silently stacking both changes. Whether to combine successful policies is a later comparison.

## Compute and tracking

The supplied training set has 2,856 clips, 703,720 frames and 629,464 stride-one 27-frame windows. Validation has 1,154 clips, 293,753 frames and 263,749 windows. E02 used 98,355 updates and recorded 6.81 active hours for training plus validation; this is historical evidence, not a fresh projection for augmentation. Benchmark the selected recipe on this Mac and verify the 8–12-hour preference before launch. Use the existing W&B project, separate run/config/source/plan/result artifacts, periodic resumable checkpoints, and local-only videos/coordinates. Meaningful checks should cover unchanged targets/caches, split isolation, temporal burst behavior, deterministic resumption and evaluation pairing.

## When to test longer context

Recommend holding 27 frames through the augmentation comparisons, then testing 81 as a distinct experiment before adding geometry by default. The case for moving it earlier is residual failures spanning most of the current context with reliable joint observations available just outside it. Do not wait for perfect occlusion handling. Use fresh models per context length, as previously agreed, and keep the chosen augmentation policy identical across the context comparison.

| Native rate | 27-frame span | 81-frame span |
| --- | ---: | ---: |
| 30 FPS (personal demo approximately) | 0.87 s | 2.67 s |
| 60 FPS | 0.43 s | 1.33 s |
| 120 FPS | 0.22 s | 0.67 s |

Spans are `(T−1)/FPS`; a frame's position within a window also affects how much reliable past/future context it has. The training release contains both 60 and 120 FPS clips. With fixed joint count, 81 frames yields nine times as many full-attention token pairs per window; total runtime and actual memory use must be measured. Do not silently change attention type at the same time. Thirteen training clips are shorter than 81 frames, so agree a short-clip/padding and exposure-comparison policy before that experiment; all validation clips are at least 81 frames. See [preflight.json](preflight.json) for inventory and frozen-source hashes.

No geometric penalty, longer-context architecture, missing-input convention, or new training run is finalized by this preparation.

## Hypothesis and interpretation

The working hypothesis is that occlusion-conditioned detector responses are a more appropriate training intervention for the observed problem than indiscriminate coordinate offsets. This remains unproven. The 3D model receives coordinates/confidence, not image appearance, and cannot directly see an occluder. It must learn useful pose/score/context cues; a confidently wrong but otherwise plausible input can remain ambiguous.

Natural occlusions already occur in the original training set. Review and annotate representative cases to ground the synthetic intervention and evaluate real failures; do not silently duplicate them, reweight actions, or call them new independent motions. Controlled occlusions create additional appearances of existing poses while retaining valid 3D supervision. Keep ordinary validation and clean training examples to detect regressions in visible-joint accuracy.

A three-frame, training-only synthetic preview uses the existing frozen ViTPose checkpoint and original person crop for both clean and occluded images on the Mac. A gray patch is centered on a projected reference landmark; labels only position the training intervention, and no visibility flag is passed to the reconstructor. This is an illustration, not a selected temporal augmentation recipe or a training run. Local outputs are under `.cache/occlusion_preview`.
