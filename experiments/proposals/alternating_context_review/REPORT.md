# Alternating attention: interpretation and context feasibility

Discussion and timing review, 2026-12-05. No next training experiment selected or numbered. The probes use training data, discard their weights, and do not evaluate validation/test targets or change existing experiment files.

## Why E07 might generalize better

E06 and E07 have the same 799,363 parameters, initial parameter values, data exposure, losses and optimization recipe. E07 changes attention connectivity to four total blocks in S→T→S→T order. Spatial blocks relate joints within a frame; temporal blocks relate the same joint across frames. After an S/T pair, any joint-time input can influence any joint-time output indirectly. This preserves a route for global information while imposing a particular structure on its processing.

**Hypothesis:** this structure is a useful inductive bias for skeleton trajectories. Full attention must learn which direct cross-joint/cross-time interactions are useful; alternating attention supplies a decomposition into pose relationships and joint trajectories. Fewer allowed attention connections do not imply fewer learned parameters or necessarily worse generalization. This is a proposed explanation, not a measured causal mechanism.

| Epoch-5 coordinate RMSE (mm) | E06 full | E07 alternating |
| --- | ---: | ---: |
| Training windows | 17.9922 | 18.8735 |
| Original-input validation, stitched predictions | 50.4192 | 48.3876 |

Slightly worse training fit and better validation are consistent with helpful structural regularization. Training and validation use different aggregation/input conditions, so their absolute gap is not a clean estimate of overfitting. One seed per architecture does not establish a universal ranking or isolate regularization from optimization effects. The selected-checkpoint comparison remains E06 epoch 4 versus E07 epoch 5; see [E07 review](../../E07/REVIEW.md).

Published precedent: [TimeSformer](https://proceedings.mlr.press/v139/bertasius21a.html) found divided spatial/temporal attention best among its tested video-classification designs. That is a different task and block design, not proof of our mechanism. [MixSTE Table 7](https://openaccess.thecvf.com/content/CVPR2022/papers/Zhang_MixSTE_Seq2seq_Mixed_Spatio-Temporal_Encoder_for_3D_Human_Pose_Estimation_CVPR_2022_paper.pdf#page=8) reports 45.1, 42.7 and 40.9 mm MPJPE for 27, 81 and 243 frames with depth/width held at 8/512; 300 frames worsens to 41.8 mm. These Human3.6M results motivate a context test, not a forecast for our smaller model or our coordinate-RMSE metric.

## Measured feasibility

Batch 32, four alternating blocks, width 128, E07 losses/inputs. Each candidate has five warmups and 25 timed updates. Evaluation cost is extrapolated from three training clips, with a metric-overhead allowance. Totals include five full epochs, five validations and the final six-condition comparison; no 2D inference is included.

| Context | Seconds/update | Projected total hours | With 20% margin | Training clips shorter than context |
| --- | ---: | ---: | ---: | ---: |
| 27 | 0.236 | 8.20 | 9.84 | 0 |
| 39 | 0.313 | 10.32 | 12.38 | 0 |
| 54 | 0.391 | 12.06 | 14.47 | 2 |
| 81 | 0.854 | 21.72 | 26.06 | 13 |

These are planning estimates, not confidence intervals or sustained benchmarks. Today's 27-frame probe projects 8.20 hours, whereas completed E07 actually took 6.45 hours; short probes, evaluation extrapolation and machine conditions introduce uncertainty. The earlier 37.33-hour estimate concerned full attention at 81 frames. Neither estimate includes the frozen 2D network.

## Proposal and unresolved controls

Prioritize context before depth: extra reliable observations around a short detection failure directly address the current hypothesis. An 81-frame model provides a clear threefold context change, but exceeds the usual 8–12-hour local preference. A 54-frame model is a useful twofold intermediate comparison at roughly 12–14.5 hours; 39 frames is closer to the overnight preference. These are alternatives for discussion, not selected runs.

Train a fresh model at the chosen context, with a fresh learned time table, preserving E07's other settings. Longer context does not impose smoothness or guarantee recovery of sustained out-of-view joints. Native rate matters: 27 observations span approximately 0.22–0.43 seconds at 120/60 FPS, while 81 span 0.67–1.33 seconds; personal footage is about 30 FPS.

Before launch, agree treatment of short clips and the comparison budget. Short clips were omitted only from these timing projections. Five epochs at a longer context change window counts, update counts and supervised frame exposures. All-window averaging also combines more overlapping predictions; a matched center-output diagnostic could help separate added context from added averaging. Judge position/velocity errors, spike tails/durations, fast-motion speed bias and timing together, plus a local personal-video comparison; lower movement magnitude alone is not evidence of accuracy. Keep test data reserved.

[Exact timings](timings.json) · [Timing script](benchmark.py)
