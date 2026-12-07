# After E08: metrics, literature and next-experiment proposal

Discussion record, 2026-12-05. E08 epoch 3 is an interim checkpoint; no new experiment is selected or launched.

## Our comparison

E07 and E08 use frozen ViTPose-B detections with RT-DETR person crops, 13 landmarks, four S→T→S→T attention/FFN blocks, width 128 and four heads. E08 uses 87 frames and 807,043 parameters; E07 uses 27 frames and 799,363 parameters. Both train from initialization on AthletePose3D with image-occlusion augmentation, coordinate MSE, supervised velocity MSE and a predicted-acceleration penalty. The five-epoch recipe uses batch 32, linear warmup and cosine decay.

Evaluation uses original detector inputs, root-relative camera coordinates, and uniform averaging of overlapping window predictions before scoring each valid source joint/frame once. Derivatives use native frame rates and never cross clip boundaries. These are validation results, not new test results.

| Metric | Definition | E07 selected epoch 5 | E08 epoch 3 |
| --- | --- | ---: | ---: |
| Position coordinate RMSE, mm | Square root of mean squared XYZ coordinate residual | 48.39 | 47.91 |
| Mean joint position error, mm | Mean Euclidean 3D joint residual; MPJPE form | 56.36 | 58.29 |
| Joint-position-error SD, mm | SD of Euclidean position residual magnitudes | 62.03 | 59.05 |
| Position-error P99, mm | 99th percentile of Euclidean position errors | 283.72 | 268.76 |
| Velocity coordinate RMSE, mm/s | Coordinate RMSE of predicted minus reference finite-difference velocity | 646.22 | 642.32 |
| Velocity-error P99, mm/s | 99th percentile of Euclidean velocity errors | 2073.04 | 1990.70 |
| Predicted jerk P99, mm/s³ | 99th percentile of predicted third-difference magnitude | 6,729,977 | 7,328,404 |

RMSE and MPJPE aggregate errors differently and cannot be converted by a fixed factor. Raw jerk includes real motion and is not itself reconstruction error. E08 improves RMSE and some tails while worsening average joint position error and jerk tails. PA-MPJPE, which aligns predicted poses by translation, rotation and scale before measuring error, has not been computed.

E08 covers 1,152 clips / 293,584 frames; the recorded E07 row covers 1,154 / 293,753. Final paired scoring will use common coverage. Five epochs also give different updates, frame exposures and overlap counts at different context lengths. This is a practical context comparison, not proof that additional temporal evidence alone caused the changes. [Exact metrics and provenance](../../E08/epoch3_review/metrics.json).

## Literature reference points

[Corrected AthletePose3D v3, Tables 4–5](https://arxiv.org/pdf/2503.07499v3#page=7): TCPFormer, Human3.6M→AthletePose3D, 81 frames, validation, MPJPE / P-MPJPE in mm:

| 2D inputs | MPJPE | P-MPJPE |
| --- | ---: | ---: |
| Ground truth | 13.65 | 10.48 |
| Original MogaNet | 114.71 | 79.67 |
| AthletePose3D-fine-tuned MogaNet | 65.47 | 42.88 |

That protocol uses the Human3.6M 17-joint skeleton and 60-epoch 3D training/fine-tuning. Our 13-point, detector-input result cannot establish a ranking against it. Use rendered corrected tables; search extraction still contains superseded values.

| Human3.6M reference | Method and detected 2D input | Context | MPJPE, mm |
| --- | --- | ---: | ---: |
| [PoseFormer](https://arxiv.org/pdf/2103.10455) | Spatial pose encoding, temporal attention, center-frame output; CPN | 81 | 44.3 |
| [MixSTE](https://arxiv.org/pdf/2203.00859) | Alternating spatial/temporal attention, sequence output; CPN | 243 | 40.9 |
| [MotionBERT, arXiv v4](https://arxiv.org/pdf/2210.06551v4#page=6) | Fused S→T / T→S streams, motion pretraining then fine-tuning; Stacked Hourglass | 243 | 37.5 |

These are results on a different dataset and protocol. They are context for methods, not a leaderboard containing E08. Paper mean per-frame velocity errors and filtered kinematic analyses also cannot be equated with our native-rate velocity RMSE or P99.

## Proposed next step and stopping criterion

Assuming the completed E08 is preferred, preserve it as a v1 candidate. Review final common-coverage metrics plus representative fast-motion/occlusion failures and fresh footage; IMG_6066 is now a development example and has no 3D ground truth.

If another training experiment is worthwhile, favor **54 frames** to find whether most quality gains survive at lower measured cost. Prior short Mac probes project roughly 12.1 hours, or 14.5 with allowance; benchmark anew before launch. Train a fresh model and agree coverage and comparison budgets. Do not reserve an experiment ID yet.

**Subsequent discussion refines this recommendation:** the user prioritizes exploring additional accuracy and correctly notes that a proven capacity bottleneck is not a prerequisite for a depth experiment. For that objective, a fresh **eight-block S→T→S→T→S→T→S→T model at 87 frames** is a reasonable next proposal. Keep width, heads, inputs and losses fixed; agree optimization budget and benchmark runtime before launch. The 54-frame proposal primarily explores efficiency. E07→E08 adds only 7,680 parameters (less than 1%), so a context gain does not establish a parameter-scaling result. Five exploratory epochs also do not establish convergence. No depth or run is selected.

Calling the v1 model complete after final evaluation and a usable demo is a reasonable project milestone. Further research remains optional and should answer a clear question, including whether extra capacity improves performance. No numeric acceptance threshold or next architecture is adopted by this proposal.

## Matching a published baseline

Two different comparisons answer different questions:

1. **Published-pipeline reference:** reproduce the corrected AthletePose3D TCPFormer checkpoint result with its prescribed frontend, data reader and evaluation first. Then score both pipelines on identical eligible validation frames and shared output landmarks. Preserve each model's native input contract. This compares complete systems, including differing detectors and pretraining; it does not isolate reconstruction architecture or reproduce the paper's 17-joint score once reduced to a subset.
2. **Controlled architecture comparison:** adapt a reference architecture to our detected 13-point inputs and train from initialization using matched training data, augmentation, output targets, context, objectives and optimization allowance. Report parameter count and compute; a separate equal-compute comparison may use different configurations. This tests architecture under our conditions and cannot inherit the paper's reported score. Input/output adaptations and the choice of reference require discussion before implementation.

Concrete matching work still needed:

- Pin corrected data, checkpoint and code versions; reproduce a reported result before interpreting an adapted result. No published checkpoint was run in this discussion.
- Verify the input condition explicitly: the supplied AthletePose3D reader constructs its default 2D input from projected reference joints and fills absent confidence with ones. A detected-input benchmark needs the detector-input preparation path; the default reader alone does not reproduce that condition.
- The released [rig mapping](https://github.com/calvinyeungck/AthletePose3D/blob/main/utils/rig.json) uses identical raw landmark groups for the 12 bilateral shoulders, elbows, wrists, hips, knees and ankles in its COCO and Human3.6M variants, including both recording types. Our ear-midpoint head is not the Human3.6M head. Score the 12 shared outputs, recenter both predictions and targets on the same hip midpoint, and report head separately. Do not fabricate new input joints to satisfy a pretrained 17-joint model.
- Align coordinate systems and scale. Our output is metric camera XYZ. Their [generator](https://github.com/calvinyeungck/AthletePose3D/blob/main/pose_3d/gendb.py) projects XY and scales relative depth; its ratio depends on camera geometry and reference root depth. The [reader](https://github.com/calvinyeungck/AthletePose3D/blob/main/pose_3d/datareader_ap3d.py) supplies a reciprocal scale factor for evaluation. Verify the chosen checkpoint's exact conversion and disclose any reference information used for scale; do not assume these outputs are already metric camera XYZ or claim equivalent monocular deployment conditions.
- Match source-frame coverage, short-clip handling, flip averaging and temporal stitching. Their supplied clip conversion uses training stride T/3 and evaluation stride T; ours uses stride one and averages overlapping predictions before computing errors.
- Use a common scorer for MPJPE, coordinate RMSE, optional PA-MPJPE, and native-time velocity/jerk diagnostics. The released [TCPFormer evaluator](https://github.com/PKU-LiuGroup/TCPFormer/blob/main/train.py) averages per-action means and accumulates window errors; ours pools valid observations after prediction averaging. Verify the exact AthletePose3D evaluation version, then report both frame-pooled and action-averaged summaries. Evaluation averaging does not change our unweighted training objective.
- Preserve validation for development. The supplied split does not establish unseen-athlete or unseen-action generalization; those remain separate studies. Match temporal filtering and derivative units before comparing continuity statistics.

Different training strides also mean five of our epochs and a paper's longer epoch schedule cannot be compared by epoch count alone. Count updates, windows, frame exposures and actual compute before judging training sufficiency.

These are proposed checks and read-only source findings, not an implementation or a new experiment.

## Architecture and publication provenance

| Reference | Publication | Main distinction from our two S/T pairs |
| --- | --- | --- |
| [PoseFormer](https://openaccess.thecvf.com/content/ICCV2021/html/Zheng_3D_Human_Pose_Estimation_With_Spatial_and_Temporal_Transformers_ICCV_2021_paper.html) | ICCV, October 2021 | Spatial features are combined into frame representations for temporal processing; center-frame output. |
| [MixSTE](https://openaccess.thecvf.com/content/CVPR2022/html/Zhang_MixSTE_Seq2seq_Mixed_Spatio-Temporal_Encoder_for_3D_Human_Pose_Estimation_CVPR_2022_paper.html) | CVPR, June 2022 | Closest attention structure: alternating per-frame joint attention and per-joint time attention, sequence output. Its reported configuration uses eight S/T pairs and width 512. |
| [MotionBERT](https://openaccess.thecvf.com/content/ICCV2023/html/Zhu_MotionBERT_A_Unified_Perspective_on_Learning_Human_Motion_Representations_ICCV_2023_paper.html) | ICCV, October 2023 | Fuses S→T and T→S streams and uses heterogeneous motion pretraining; five dual-stream modules, width 512. |
| [TCPFormer](https://github.com/PKU-LiuGroup/TCPFormer) | AAAI, 2025 | Learned pose-proxy features exchange information with frame features through cross-attention and modify temporal correlations. Original paper reports 16 modules, width 128; modules are not equivalent to our individual attention blocks. |

Details: [MixSTE architecture and ablations](https://arxiv.org/html/2203.00859v4), [MotionBERT implementation](https://arxiv.org/html/2210.06551v4), [TCPFormer method](https://arxiv.org/html/2501.01770v1). Our independent implementation has shared attention weights across spatial positions or temporal tracks within each block, learned joint/time embeddings, pre-normalization and a shared linear XYZ head; it is structurally closest to a small alternating encoder, not a reproduction of the full MixSTE training method.

Dataset papers: [AthletePose3D](https://openaccess.thecvf.com/content/CVPR2025W/CVSPORTS/html/Yeung_AthletePose3D_A_Benchmark_Dataset_for_3D_Human_Pose_Estimation_and_CVPRW_2025_paper.html), CVSports workshop at CVPR, June 2025; [SportsPose](https://openaccess.thecvf.com/content/CVPR2023W/CVSports/html/Ingwersen_SportsPose_-_A_Dynamic_3D_Sports_Pose_Dataset_CVPRW_2023_paper.html), CVSports workshop at CVPR, June 2023. These introduce datasets/evaluations, rather than an additional reconstruction architecture. Workshop publication is distinct from the main CVPR conference track.

## Publication direction

The user is exploring a publication contribution, not merely benchmark compatibility. The shared task makes comparison relevant. A potential empirical contribution is that a compact, directly supervised lifter preserves athletic motion accuracy and temporal fidelity under real detector failures at materially lower reconstruction cost than suitable reference systems. This is a hypothesis; current unmatched aggregate numbers do not demonstrate it.

Prior work already addresses much of the ingredient list. [Hoang et al., CVPR Workshops 2024](https://openaccess.thecvf.com/content/CVPR2024W/TCV2024/papers/Hoang_Improving_the_Robustness_of_3D_Human_Pose_Estimation_A_Benchmark_CVPRW_2024_paper.pdf) evaluates video corruptions and proposes noisy-pose augmentation and confidence-aware lifting. [Lino et al., arXiv v3, February 2026](https://arxiv.org/abs/2504.10350) studies realistic occlusion patterns and detector-informed input corruption across nine lifters. [MotionAGFormer, WACV 2024](https://openaccess.thecvf.com/content/WACV2024/html/Mehraban_MotionAGFormer_Enhancing_3D_Human_Pose_Estimation_With_a_Transformer-GCNFormer_Network_WACV_2024_paper.html) explicitly studies accuracy/efficiency; newer compact references also need review. This bounded scan does not establish novelty or survey every competitor.

Proposed evidence gate: first run a corrected published AthletePose3D pipeline on matched observations and the 12 common body landmarks. If competitive, compare a credible compact reference, then verify the claimed advantage across seeds and held-out recordings/athletes or an external labeled dataset. A compact advantage against only a large historical model is insufficient to establish an efficiency frontier.

Report position accuracy, severe velocity/jerk errors, failure rates and relevant joint-angle/event-timing errors alongside parameter count, memory and measured reconstruction runtime. Separate reconstruction cost from full frontend-plus-reconstruction cost: the frozen 2D estimator currently dominates measured Mac inference. Use recording/athlete-level uncertainty rather than treating correlated frames as independent. Preserve true high-speed motion; lower raw motion magnitude alone is not success. Occlusion benefits require both clean and occluded evaluation, with synthetic and verified natural conditions distinguished.

A systematic result about failure recovery, measurement validity or accuracy versus compute can support an empirical/application paper without a new attention mechanism. Adding depth, context or standard derivative losses alone is model development; a publication needs a reproducible, useful finding beyond those choices. No novel-method, first-ever, state-of-the-art, acceptance or generalization claim is established. No additional implementation, baseline download or run is authorized here.
