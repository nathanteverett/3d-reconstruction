# Monocular 3D Athletic Motion Reconstruction — Roadmap

Last updated: 2026-12-01
Current stage: [Full-data baseline run 1 (E10)](https://forge.coreweave.com/wandb/nathanteverett/3d-reconstruction/runs/ba9b8d61) is running on the Mac: batch 32, five full shuffled epochs without replacement, unweighted coordinate MSE, 1,000-update linear warmup then cosine decay. All 5,154 clips are verified locally; the measured run projects 7.3 hours, or 8.8 with a margin. [Run plan](experiments/E10/PLAN.md), [benchmark](experiments/E10/results/mac_training_batch32.json).

## Purpose and working agreement

Build and understand a monocular system that reconstructs athletic motion as an animated 3D skeleton. Prioritize architectural understanding, independent implementation, and rigorous experiments over infrastructure or novelty.

This is a collaborative architecture-design and learning project. **Discuss unresolved decisions with the user before adopting them, and discuss the implementation scope before beginning implementation.** A proposal in this document is not an approved design choice. Update this record as discussions and experiments occur.

Status vocabulary:

- **Agreed:** explicitly established in the planning session or a later discussion.
- **Proposed:** a candidate approach, workflow, or hypothesis awaiting discussion.
- **Finding:** an observation supported by an identified experiment and its limitations.
- **Open:** a question that still needs evidence or a decision.
- **Deferred:** intentionally outside the initial scope; reconsider only through discussion.

## Agreed scope and constraints

- Use monocular video input and free or inexpensive training data.
- Prefer this Mac for benchmarking and training. Benchmark every run locally first; consider cloud only when measured local limitations justify it. An overnight local run of roughly **8–12 hours** is acceptable before discussing cloud.
- Keep approximately **$100 available as a cloud GPU fallback budget**, not a default training allocation.
- Independently implement the reconstruction transformer; use a frozen pretrained 2D pose estimator.
- Establish a working model before introducing novel features.
- Compare reconstruction accuracy, velocity accuracy, parameter count, computational cost, and generalization.
- Keep infrastructure proportionate to a small research project.
- Work on **one experiment at a time**. Review its evidence before selecting or revising the next experiment. Later experiment IDs are candidates, not a queued execution plan.
- Use W&B as the primary place to visualize experiments and version their plans, configurations, inputs, and results; retain readable planning documents locally.

AthletePose3D and SportsPose are selected. E01 used frozen ViTPose-B with image-only RT-DETR crops, the adopted 13-point skeleton, and an independently implemented four-block full-attention reconstructor. Pilot settings were width 128, four heads, learned joint/time tables, and coordinate MSE; exact choices and motivations are in the [E01 plan](experiments/E01/PLAN.md). W&B records the plan, source, manifests, metrics, and checkpoint. The first bounded run is complete, with $0 cloud spending. Fresh 3D models are required at each context length (D26). The 81-frame candidate and other attention arrangements remain pending review; broader evaluation, velocity supervision, and scaling decisions remain open.

## Agreed architectural decisions

Source for D01–D11: the user's planning-session summary, recorded on 2026-11-27, with D02 clarified in the later discussion. D12–D24 record the user's subsequent clarifications and approvals and the recovered discussion. The decisions are agreed; the motivations below are **working interpretations to confirm**, not additional agreements or experimental findings.

| ID | Agreed decision | Working motivation / consequence |
| --- | --- | --- |
| D01 | Monocular video input. | Make reconstruction possible from one camera; depth ambiguity remains part of the problem. |
| D02 | Frozen pretrained 2D pose transformer providing joint coordinates and scalar detection confidence. | Concentrate learning and compute on 2D-to-3D reconstruction. Preserve the simple coordinate/confidence input path; the user has now requested a concrete estimator recommendation, recorded in P02. |
| D03 | Independently implemented spatiotemporal transformer. | Develop understanding of attention, tensor organization, and architectural tradeoffs. |
| D04 | Encoder-only architecture with a coordinate regression head. | Directly map observed pose sequences to 3D coordinates. Exact head structure remains open. |
| D05 | Bidirectional temporal attention without causal masking. | Use past and future observations within a context window; inference requires future context. Padding or missing-data masks remain separate questions. |
| D06 | Many-to-many reconstruction, initially preserving temporal resolution. | Predict a 3D pose for every input frame and retain motion timing. Window stitching remains open. |
| D07 | Root-relative 3D Cartesian coordinates in the camera reference frame. | Remove root translation while retaining camera-axis orientation. The root joint, units, and axis conventions remain open. Global trajectory is not represented by this target. |
| D08 | Animated 3D ball-and-stick visualization. | Inspect motion continuity and visible reconstruction failures alongside numerical metrics. |
| D09 | Begin with position regression supervision. | Establish the simplest agreed training objective before adding motion supervision. Coordinate MSE was subsequently selected in D17. |
| D10 | Follow with a velocity-loss ablation. | Test whether explicit motion supervision changes velocity and position accuracy; improvement is a hypothesis. |
| D11 | Defer hard kinematic constraints, separate derivative heads, and uncertainty estimation. | Limit interacting design choices until a working model and interpretable baselines exist. Detector confidence in D02 does not imply a learned uncertainty head. |
| D12 | Use AthletePose3D and SportsPose as the project datasets. | The earlier working sequence was AthletePose3D first, with SportsPose as an additional source or generalization benchmark. Access and array inspection are verification tasks, not a fresh dataset search. |
| D13 | Experiment with three candidate attention arrangements. | The recovered three-way menu was full joint-time attention, spatial encoding followed by temporal encoding, and alternating spatial/temporal attention. Exact block implementations remain open; the MLP is not one of these three. |
| D14 | Start with the existing scalar confidence; defer covariance modeling and dedicated occlusion mechanisms. | Avoid turning possible later improvements into prerequisites for the first reconstruction model. |
| D15 | Use one token per joint observation, at each frame. | The user endorsed joint tokens. Preserve joint and time axes; feature representation and positional encodings are discussed in P03. |
| D16 | Use Weights & Biases runs and Artifacts for experiment tracking and data/model versioning. | Explicit user choice. Record configurations, metrics, provenance, and reproducible artifacts without building separate tracking infrastructure. |
| D17 | Train with coordinate MSE and report coordinate RMSE. | User explicitly agreed to P05. Keep a simple position objective; velocity supervision remains a separate later ablation. Additional MPJPE reporting is still proposed. |
| D18 | Start the attention study with four encoder blocks; consider expanding capacity after initial evidence. | Agreed 2026-11-29. A result at one small size establishes neither a scaling law nor an architecture ranking that persists at larger sizes. Width, heads, and exact block layouts remain under discussion. |
| D19 | Before every experiment, review capacity, demonstrated learning capability, and compute requirements together; select the experiment accordingly. | Agreed 2026-11-29, particularly relevant to full attention. Passing a memory check is not evidence of adequate capacity or optimization. State the question and comparison controls before allocating a run. |
| D20 | Use a 27-frame cost check followed by 81 frames as the first serious context candidate; prioritize longer context among possible early follow-ups. | Accepted planning direction on 2026-11-29. This does not commit to a full 81- or 243-frame run before profiling and discussion. Retain a reconstruction per input frame. |
| D21 | Build the initial joint contract around the frozen 2D estimator's actual outputs; train on those detected inputs. Dropping points is allowed; do not add new anatomical landmarks to the initial schema. | Clarified 2026-11-29. The user also suggested compressing facial detections into one head point; the fixed ear-midpoint aggregation and target were subsequently adopted in D25. Recover compatible labels where possible instead of expanding to an H36M torso schema. |
| D22 | Run one experiment at a time and use its results to determine what happens next. | Agreed 2026-11-30. Review completed, failed, or inconclusive work before proceeding. The three-way attention study remains the research direction; exact next runs and their settings are conditional on evidence. |
| D23 | Benchmark every run on this Mac first and prefer local training; cloud is a fallback when necessary. | Agreed 2026-11-30. The user accepts roughly 8–12 hours overnight for one local training run before discussing cloud. Estimate from measured throughput and memory; do not infer feasibility from hardware specifications alone. |
| D24 | Use W&B to visualize and version each experiment, including its plan and outcomes. | Agreed 2026-11-30, extending D16. Preserve what was planned when each run started and explain later revisions. Exact naming and artifact organization below are implementation proposals. |
| D25 | Use twelve body points plus one fixed ear-midpoint head: equal-weight detector ears in 2D; equal-weight released L_Tragion/R_Tragion in 3D. | Adopted 2026-11-30 when the user accepted the head recommendation and authorized starting E01. Keep midpoint geometry fixed as confidence changes; this represents head position, not orientation. Actual detector correspondence, aggregate confidence, and missing-detection handling still require verification/specification. |
| D26 | Train a fresh 3D reconstruction model for each context length in the context-window experiment. | Clarified by the user on 2026-11-30. Keep the pretrained 2D estimator frozen; do not warm-start longer-context reconstructors from shorter-context checkpoints. Learned time tables are initialized at each model's chosen length, so resizing is irrelevant to this comparison. |
| D27 | Move from the one-clip fitting check to broader-dataset training as the next experimental direction. | Agreed 2026-11-30 after the user clarified the scope of E01. Both completed runs used only 186 frames of one clip; they provide no held-out accuracy. Exact train/validation/test assignments, coverage, budget, and run protocol remain for discussion. This does not select another architecture or start a run. |
| D28 | Accept the reported 60/20/20 train/validation/test split policy for the broader AthletePose3D baseline, using the supplied partitions. | Agreed 2026-11-30: “I think the 60 20 20 is fine.” Ratio selection is settled; verifying source identities and recording/view separation, freezing the manifest, and deciding training sampling remain necessary. This does not select unseen-athlete evaluation or authorize random splitting of frames/windows. |
| D29 | Execute the next experiment on the full AthletePose3D release, retaining the current 27-frame reconstruction approach. | Authorized 2026-11-30: “Do the experiment on the full set.” Recorded as E10. Account explicitly for all training/validation/test coverage and any preparation failures. After the measured local frontend cost exceeded the overnight preference, the user requested finding the cheapest cloud option. Provider access, measured GPU cost, and the full training budget still need concrete preparation; no architectural ablation is added. |
| D30 | **Superseded for run 1 by D33.** Originally: sample recording groups uniformly, then a camera view and a contiguous 27-frame window within the selected group. | Agreed 2026-11-30: user selected “Equal recording groups.” Reduce weighting caused by recording duration and camera count. This does not balance movement classes or establish athlete-disjoint evaluation; retain per-movement reporting and verify group identities. Replacement was an implementation assumption, not an explicitly accepted requirement; the user challenged it on 2026-12-01. Preserve the balancing goal while discussing an epoch-based alternative. |
| D31 | Automatically continue the same full-release 2D extraction across bounded stages overnight, reusing verified completed clips. | Authorized 2026-11-30: user requested continuation after the four-hour cap. Use a one-time cloud coordinator, preserve the frozen frontend and cache contract, retain all failure reports, and stop automatically at verified completion or a bounded review-needed outcome. This does not authorize new architectures, augmentation, or another experiment. |


| D32 | Include the reviewed crop-recovery inputs in E10's separate prepared cache, retaining Mac/backend and interpolation provenance. | User judged box interpolation successful and authorized moving to training. Retain noisy predictions/confidence, original CUDA files, and the eight local source versions. Recovery covers only the reviewed gaps; it is not a general long-gap or edge-gap policy. |
| D33 | Train run 1 with complete shuffled epochs without replacement and unweighted coordinate MSE; do not balance recording groups or actions. | User explicitly chose unweighted MSE after discussing why weighting and action holdouts answer different questions. Supersedes D30 for this run. Report per-movement errors and consider targeting only if evidence motivates it. |
| D34 | Use batch 32, five epochs, AdamW peak LR 0.001, 1,000-update linear warmup and cosine decay to 0.00001; full validation each epoch and one final test of the best-validation-RMSE checkpoint. | User accepted batch 32 and the complete recipe. Keep width/context/attention fixed. Validate after averaging overlapping predictions per unique frame. The new Mac benchmark fits the 8–12-hour preference. |

Conceptual pipeline reflecting these agreements. E01 implements a linear feature projection, learned joint/time tables, and a shared linear coordinate readout; later variants remain subject to discussion. The joint schema follows detector outputs (D21) with the 13-point ear-midpoint contract (D25); target-validity and confidence-aggregation details remain open. `J_in` and `J_out` distinguish retained input context from supervised outputs, without implying additional anatomical landmarks.

```mermaid
flowchart TD
    V["Monocular RGB video"] --> F["Frozen 2D pose transformer<br/>ViTPose-B frozen; E01 checkpoint pinned"]
    F --> K["2D detections per frame<br/>(u, v, confidence)"]
    K --> P["12 body points + fixed ear-midpoint head<br/>Normalize and form T-frame windows"]
    P --> E["Project joint features to width D<br/>Add joint identity and time information"]
    E --> A["Our trainable encoder: 4 blocks<br/>Full / alternating / staged attention<br/>Bidirectional; preserve T"]
    A --> H["Coordinate regression head<br/>12 body points + ear-midpoint head"]
    H --> Y["3D output: B × T × J_out × 3<br/>Root-relative camera-frame (x, y, z)"]
    Y --> Z["Animated ball-and-stick skeleton<br/>One reconstructed pose per input frame"]
    G["Corresponding dataset 3D labels<br/>Camera transform, root and label validity"] -. "training only" .-> L["Coordinate MSE<br/>Valid-target masking; report RMSE"]
    Y -. "training only" .-> L
```

Only our reconstruction model is trained; the 2D estimator stays frozen. Dataset 3D labels supervise training and are not inference inputs. Velocity is initially derived from output positions; the later ablation adds velocity loss, not a separate velocity head.

The proposed controlled schedules remain `G → G → G → G`, `S → T → S → T`, and `S → S → T → T`. G attends over every joint-time token; S over joints within each frame; T over frames for each joint. Each attention operation belongs to a block with residual connections, normalization, and a feedforward sublayer. The three arrangements and four initial blocks are agreed; these exact schedules and sublayer details are still proposals.

The per-frame MLP is an **optional assistant-proposed baseline under discussion**, not a prerequisite for this architecture. It appeared in the earlier assistant's milestones and handoff summary; those mentions did not establish a separate user decision to require it. The previous mandatory MLP-first roadmap is superseded by the clarification below.

## Learning context recovered from the earlier conversation

Source: [Project Ideas for ML Careers](chatgpt-conversation://6afdf89e-3548-83e8-9d20-8ce395d0b145), reviewed on 2026-11-27. These are discussion priorities and motivations, not new architectural agreements.

- Understand and independently build the architecture, with a compelling animated demonstration; investigate novel features after the first model works.
- Explain how spatial and temporal attention move information between joints and frames, including indirect interactions after alternating blocks.
- Distinguish output sequence length, reconstruction frame rate, and causal versus bidirectional context.
- Explain how a regression head converts contextual embeddings into coordinates without requiring a transformer decoder.
- Distinguish deriving velocity/acceleration from predicted positions, supervising those derivatives, and predicting them with separate heads.
- Treat example dimensions, confidence feature wiring, positional embeddings, and block arrangements in the previous assistant's explanations as proposals until discussed and agreed. Joint-level tokenization has since been endorsed in D15.

Use visual explanations and small worked examples during discussion. Dataset inspection still gates implementation, but need not precede conceptual architecture learning.

## Open decisions

Only unresolved design details belong here. The prediction targets, selected datasets, pretrained 2D front end, bidirectional many-to-many reconstruction, and three attention experiments should not be reopened as broad choices. Examples below are not defaults.

| ID | Open question | Evidence or discussion needed | Needed before |
| --- | --- | --- | --- |
| Q04 | Does the adopted joint/coordinate contract hold across the remaining recordings and SportsPose? | E01 settles 13 points, ear-midpoint confidence, camera axes, metre units, hip-midpoint root, and finite-target masking for its inspected clip. Verify broader correspondence and missing-detection cases before expanding data. | Broader data preparation |
| Q06 | Which context length should be tested next, and under what comparison protocol? | D20 establishes 27 versus 81 as the early direction; D26 requires fresh models at each length. E01 uses all full windows and uniform overlap averaging. Control native sampling, clip eligibility, evaluation frames, padding, and training exposure in the context comparison. | Context experiment |
| Q08 | What capacity and exact factorized block layouts should subsequent comparisons use? | E01 uses width 128, four heads, four pre-LayerNorm blocks, expansion four, and a shared linear head. Its rough fit does not establish sufficient capacity. Apply D19; exact alternating/staged blocks and scaling remain open. | Next attention/capacity comparison |
| Q09 | What later velocity objective and broader metric aggregation should we use? | E01 uses coordinate MSE on valid targets and unique-frame coordinate RMSE. Define finite differences, physical time, velocity weight, valid endpoints, and cross-clip aggregation before that ablation. | Velocity supervision / broader evaluation |
| Q10 | What remains in the held-out evaluation protocol? | The supplied 60/20/20 split policy is accepted (D28); do not reopen the ratio. E10 freezes the supplied split, full unique-frame RMSE evaluation, and best-validation checkpoint selection (D34). The content screen found no matching declared-index segments but cannot certify all source independence. Repeated seeds, action/athlete holdouts and comparison fairness remain future decisions. E01 remains training-only. | Generalization claims |
| Q11 | How much optimization and tuning should subsequent comparisons receive? | E10 run 1 is settled: batch 32, five epochs and warmup/cosine (D34). Review its convergence and runtime before choosing a later experiment's budget. | Next experiment |

Q01 is retired as a standalone scope question: movement categories are supplied by the selected datasets; choosing position versus velocity is a separate output/supervision question already covered by D09–D10. Any held-out action evaluation belongs to Q10. Q02 and Q03 have moved to the verification notes below. Q05 (normalization) and Q07 (joint/time encodings) are resolved for E01: aspect-preserving image normalization and learned joint/time tables. These pilot choices are not claims of optimality. Frozen pretrained frontend weights are pinned; the 3D reconstructor is independently initialized.

### Verification and source-recovery notes, not new architecture choices

- **Q02 — Selected data:** inspect AthletePose3D and SportsPose access, versions, annotations, calibration, timestamps, and split definitions. The earlier working sequence was AthletePose3D first; SportsPose's precise training versus external-test role belongs to Q10.
- **Native frame rates:** AthletePose3D reports 120 FPS for running and 60 FPS for track and field and figure skating ([paper, Section 3.1](https://arxiv.org/html/2503.07499v3)); SportsPose reports 90 FPS ([paper, Table 1](https://arxiv.org/html/2304.01865v1)). These are source properties, not arbitrary model settings. Verify the released arrays retain these rates. Window duration is still a model choice.
- **Q03 — Estimator record gap:** no specific estimator name or checkpoint was found in the reviewed relevant turns. The user subsequently asked which to use; P02 now provides a concrete recommendation for discussion without claiming a prior selection.
- **Three-way comparison provenance:** the earlier chat explicitly listed staged spatial-then-temporal, alternating spatial/temporal, and full joint-time attention. MotionBERT's dual-stream arrangement was discussed separately and is not silently added as a fourth experiment.
- **Optional MLP:** discussed as a possible baseline, not adopted as a mandatory milestone. Feedforward 2D-to-3D lifting has published precedent ([Martinez et al., ICCV 2017](https://arxiv.org/abs/1705.03098)); its value on our athletic data remains untested.

## Current design discussion

### P02 — Frozen ViTPose-B front end

**Selected and exercised in E01:** frozen `usyd-community/vitpose-base-simple`, revision `a93ac0c67e0b7e2c55287d21d4c460c8f3c54d45`, with frozen RT-DETR person boxes selected by image-only temporal overlap. Cached actual coordinates/scores for the 186-frame pilot; no label-derived input coordinates or crops. This is not a claim of the best estimator on our data. [Pinned frontend record](experiments/E01/frontend_versions.json).

- The [model card](https://huggingface.co/usyd-community/vitpose-base-simple) and [Transformers documentation](https://huggingface.co/docs/transformers/model_doc/vitpose) provide an existing inference path. Its [configuration](https://huggingface.co/usyd-community/vitpose-base-simple/blob/main/config.json) defines 17 COCO keypoints.
- It is a top-down pose estimator: it needs a person bounding box/crop. AthletePose3D documents YOLOv8 detection files; verify their frame associations and provenance before reuse. Arbitrary-video inference will need person detection as part of the front end ([dataset README](https://github.com/calvinyeungck/AthletePose3D/blob/main/README.md)). Box selection remains an integration detail, not a new trainable reconstruction component.
- AthletePose3D evaluated ViTPose competitively, but those results followed dataset-specific fine-tuning and do not establish the accuracy of our proposed frozen public checkpoint ([paper, Sections 3.2 and 5.1](https://arxiv.org/html/2503.07499v3)). Start by inspecting a small training/validation sample before committing to a full extraction pass. A larger ViTPose checkpoint is a fallback to discuss if base-model input quality is inadequate.
- Keep one fixed detector checkpoint and extraction configuration across attention experiments. Do not select a detector on final test results.
- COCO's 17 joints are not the same skeleton as Human3.6M's 17 joints. The final joint mapping and supervised joint subset must be explicit; unavailable anatomical landmarks must not be treated as interchangeable labels.

### P03 — Tensor contract and framewise reconstruction

D06 means one predicted 3D pose per input frame in our initial design. Context-window length determines how many frames the model processes together, not which frames receive outputs. For example, a 60-frame window produces 60 poses; it does not produce only one pose or lower the output frame rate. Non-overlapping windows and overlapping windows are both compatible with this; overlap requires a prediction-aggregation rule.

**Proposed feature contract:** `X: [B, T, J_in, 3]`, where the final axis is `(u_normalized, v_normalized, confidence)`. Keep timestamps/frame-rate metadata separately so temporal encodings and derivative calculations can use elapsed time. D21/D25 establish twelve detected body points plus the fixed ear-midpoint aggregate for E01. Input confidence and 3D target validity are separate quantities (P10).

The input's `3` counts three scalar features: two image-plane coordinates and one detection score. It is neither RGB nor three spatial dimensions. RGB pixels enter the frozen 2D estimator upstream; the reconstruction transformer's target channels are the separate `(x, y, z)` coordinates. A token may therefore look like `(0.25, -0.10, 0.92)` after coordinate normalization, without implying any color or measured depth.

```text
coordinates + confidence   [B, T, J_in, 3]
shared feature projection  [B, T, J_in, D]
full-attention view        [B, T*J_in, D]
contextual embeddings      [B, T, J_in, D]
coordinate regression head [B, T, J_out, 3]  → (x, y, z)
```

Input and output both have three channels but represent different quantities. E01 uses `[4,27,13,3] → [4,351,128] → [4,27,13,3]`, with a shared per-token `128 → 3` head. Its input adds learned joint identity and learned window-position embeddings. Each later context-length model is initialized independently, with its own time table (D26). The earlier expanded-H36M readout is set aside by D21.

**Joint-schema evidence, clarified by A01 on 2026-11-30:** AthletePose3D supplies COCO-style and Human3.6M-style exports of its motion-capture data. In the five inspected raw-release clips, `_coco.npy` contains **2D projections `[T,17,2]`**, whereas `_h36m.npy` contains **3D world coordinates `[T,17,3]`**; the unsuffixed `.npy` contains the larger raw 3D marker set. Earlier discussion of a COCO-style export did not establish that it was a 3D target array. Human3.6M here names a skeleton convention, not an additional training dataset. The [rig definition](https://github.com/calvinyeungck/AthletePose3D/blob/main/utils/rig.json) and [mapping function](https://github.com/calvinyeungck/AthletePose3D/blob/main/utils/mapping.py) show both reordered shared landmarks and differing landmark sets. All four eye/ear projection slots are NaN in the inspected samples, while raw ear-region markers are present and finite. Per-file marker names, camera transforms, valid-target rules, and anatomical definitions still need an agreed training contract. Inputs must come from the frozen detector; these supplied projections are labels, not detector predictions or confidences. See the [A01 report](analysis/data_audit_2026-11-30/REPORT.md).

### P04 — Model capacity and a controlled block comparison

**Partly adopted on 2026-11-29:** four encoder blocks are agreed as the initial depth (D18). Embedding width 128, 4 heads (32 channels per head), feedforward expansion 4 (hidden width 512), pre-normalization residual blocks, and a shared linear `D → 3` output head remain proposals.

- Width controls representation capacity and strongly affects projection/MLP parameters; depth controls successive rounds of information exchange.
- Heads provide multiple learned attention patterns, not predefined body parts. At fixed embedding width, increasing the number of heads divides that width rather than multiplying the projection parameter count.
- Feedforward sublayers apply nonlinear transformations independently to each already-contextualized token. Their width is separate from attention connectivity.
- Discuss block counting before matching model sizes. An alternating spatial/temporal pair commonly contains two attention operations, so four pairs are not comparable to four full-attention blocks by nominal depth alone.
- One proposed controlled comparison keeps the joint-time grid and four equal-width attention-plus-MLP blocks in every variant: full `G-G-G-G`, alternating `S-T-S-T`, staged `S-S-T-T`. Here G means full attention, S spatial, and T temporal. This isolates the attention schedule reasonably well with similar projection parameter counts. It is a proposal for our experiment, not an exact reproduction of PoseFormer's frame-aggregation architecture. Adopting frame aggregation in the staged variant would introduce another design difference to discuss.

**Evidence and limits, added after the user requested justification:** the proposed 128/4-head/4-block configuration is a budget-oriented pilot, not a configuration demonstrated optimal by the cited papers.

| Proposal | Evidence or motivation | What the evidence does not establish |
| --- | --- | --- |
| Width 128 | MixSTE Table 7 reports 47.9/46.1/45.1 mm at widths 128/256/512, holding depth 8 and T=27 fixed. Width 128 is a viable small reference; widening can matter. | These results do not establish adequate capacity for our full-attention athletic model. |
| Four blocks | Low initial cost; permits two S and two T blocks in schedule comparisons. MotionBERT Table 8 reports depth 4/5/6 results of 39.7/39.2/40.4 mm in its own architecture. | A MotionBERT depth unit is not one of our blocks; its results do not validate four full-attention blocks. |
| Four heads | At D=128, gives 32 channels per head while retaining multiple attention patterns. | No task-specific evidence found establishing four as optimal. MotionBERT uses eight; head count is a secondary pilot variable. |
| Feedforward expansion 4 | The original Transformer uses width 512 and feedforward width 2048. | This is an architectural precedent, not a pose-specific optimum. |
| Pre-normalization | Xiong et al. analyze better-behaved initialization gradients for Pre-LN. | It does not guarantee convergence or eliminate the need to choose a training schedule. |
| Linear D-to-3 head | A simple coordinate readout keeps the experiment focused on encoder representations; MixSTE uses a D-to-3 regression readout. | Linear versus deeper heads has not been tested in this project. |

Sources: [MixSTE, Table 7 and Section 3](https://arxiv.org/html/2203.00859v4), [MotionBERT, Table 8](https://arxiv.org/html/2210.06551v4), [original Transformer, Section 3.3](https://arxiv.org/html/1706.03762v7), [Xiong et al., ICML 2020](https://arxiv.org/abs/2002.04745).

For four standard blocks with expansion r=4, projection/MLP matrix weights total approximately `4*(4+2*r)*D^2`: 0.79M at D=128, 3.15M at D=256, and 12.58M at D=512. These calculated counts exclude biases, normalization, embeddings, and the head; they are not training-cost measurements. A 128-to-256 check is one possible capacity comparison, not a universal prerequisite or a sufficient scaling study. D19 now requires a capacity/capability/cost review before every experiment. Additional dimensions and runs require discussion.

**Interpretation limit:** report architecture comparisons as conditional on the tested width, depth, context, data, and training effort. Scaling only the apparent small-model winner cannot establish that it remains the best architecture. If budget permits a later ranking check, include a credible competing arrangement at the larger setting; otherwise keep the conclusion local. Even two sizes do not establish a scaling law. Greater attention connectivity is not itself evidence of sufficient learned capability.

### P05 — Squared-error supervision (adopted as D17)

The user explicitly agreed to train with coordinate MSE and report coordinate RMSE. For N valid joint observations, the proposed detailed reduction is `MSE = sum(||predicted_position - target_position||^2) / (3*N)` and `RMSE = sqrt(MSE)`.

For a fixed collection of errors, MSE and RMSE have the same minimizer, but taking the square root changes gradient scaling; averaging separate batch/clip RMSEs also changes aggregation. RMSE is not the same as MPJPE (mean Euclidean joint distance). Additional MPJPE reporting remains proposed. Valid-joint treatment, physical units, and reporting aggregation still need agreement; do not reopen MSE versus RMSE as an undecided objective. Velocity supervision remains a later ablation, with weighting chosen consistently with its units.

### P06 — Data split and artifact plan

**Split policy agreed (D28):** use the supplied AthletePose3D train/validation/test partitions, reported as 60/20/20. The ratio is settled. Verification of recording/view separation and identity remains necessary because the ratio alone does not establish independence by subject or performance. The public preprocessing [code](https://github.com/calvinyeungck/AthletePose3D/blob/main/pose_3d/gendb.py) consumes pre-existing directories rather than documenting how assignments were chosen.

- Keep all frames, overlapping windows, and synchronized camera views of one underlying performance in one partition; assign partitions before window extraction.
- Prefer a subject holdout when claiming unseen-athlete generalization. AthletePose3D has only eight athletes, including one track-and-field athlete; a universal subject-disjoint split with every sport represented in every partition is therefore not feasible. Distinguish unseen performances from unseen athletes rather than conflating them ([paper, Table 2](https://arxiv.org/html/2503.07499v3)).
- Propose using SportsPose as an untouched external evaluation set initially, subject to joint compatibility and access. Its role is still open, not yet adopted as a final test set.
- The AthletePose3D paper's 3D benchmark uses ground-truth 2D inputs, and its released preprocessing projects 3D annotations. Do not treat those inputs as detected keypoints. Keep a ground-truth-2D diagnostic condition separate from the detector-input experiment.
- Preserve the agreed supplied partitions, verify the source assignments, and freeze them in a versioned manifest. Use validation rather than test performance for selection. If an actual overlap is found, discuss the necessary correction rather than silently repartitioning data.

**2026-11-30 inspection update:** the cached raw archive index contains 2,856 training, 1,154 validation, and 1,144 test video files. These are camera-view files, not independent performances. Directory labels overlap between partitions; the release README calls them subjects, but persistent identities across partitions/sports have not been established. The cached `S1/Axel_10_cam_1` metadata also repeats the same source filename with overlapping frame ranges across partitions. A comparison of 142 shared raw landmarks over 183 matching source-frame indices finds different training/validation world-coordinate arrays (median distance 1,765.81 mm), so naming/range overlap alone is not proof of duplicate footage or leakage. Recording and athlete identity still need resolution; no full split audit or unseen-athlete claim is complete. Only existing metadata was inspected for the test partition; no test predictions or error measurements were made.

**Adopted scope:** the supplied partition is selected for the broader baseline; its separation still needs verification. Keep unseen-athlete evaluation as a distinct protocol: the paper includes only one track-and-field athlete, so a universal athlete-disjoint split cannot preserve every sport in every partition. Acceptance of 60/20/20 does not establish an unseen-athlete claim.

**Movement-balance finding and proposal:** the [filename inventory](analysis/balance_audit_2026-11-30/REPORT.md) finds 159 apparent running recording groups, 20 per individual skating jump, 17–18 per throw family including `_error` variants, and six `Comb` groups in training. Camera multiplicity, duration/FPS, and valid-window coverage also affect exposure; filenames alone do not measure all of these. All raw action-name categories occur in all three partitions. Proposed: discuss movement-balanced training sampling while retaining coordinate MSE, and report per-movement errors alongside overall and explicitly labeled equal-movement summaries. Resolve `Comb`/`_error` semantics and valid-window counts before selecting weights; avoid assuming equal category weights are automatically optimal. No sampler, loss weighting, filtering, or resampling of validation/test has been adopted.

**Temporal sampling clarification (proposal under discussion):** the user suggested accepting approximate 60/20/20 proportions to respect recording groups. Split membership and training-example sampling are separate operations. Assign each complete underlying performance, including all synchronized camera views and related segments, to exactly one partition before generating windows. If constructing a new grouped manifest is necessary, use a reproducible random assignment of whole groups, approximately stratified by movement where group counts permit; do not independently divide each recording's frames or overlapping windows among the three sets. Exact group/video/frame/window percentages can differ and should be reported rather than forced to match. This proposal does not itself replace the supplied partitions or create a new split.

Within training, randomly select a recording, view, and valid start position, then take 27 consecutive frames in their original temporal order. Training windows can overlap within the training partition, and their batch order can be shuffled: the current encoder processes each window independently. Movement balancing changes how often a training movement/group is selected; it does not scramble frames within a window. Validation/test evaluation should use fixed coverage and aggregate overlapping predictions once per frame. Any future context comparison uses the same split identities. No data loader, sampler, or new split has been implemented from this discussion.

**W&B is agreed (D16); artifact contents below are proposed:** dataset/version and split manifests; joint mapping and normalization metadata; cached detector coordinates/confidences with detector revision and crop provenance; training configurations and checkpoints; predictions, metrics, and representative animations. Each run should link its input and output artifact versions, seed, code revision/snapshot, and measured compute cost. W&B Artifacts supports dataset/model versioning and lineage ([official overview](https://site.wandb.ai/artifacts/)). E01 now versions plans, source, manifests, metrics, and model checkpoints in W&B. Raw video, labels, cached coordinates, and motion visuals stay local; their manifests/hashes provide version references.

### P07 — Temporal-context evidence and proposed pilot

These are published observations, not findings from our project:

| Reference | Temporal context evidence |
| --- | --- |
| [PoseFormer, Table 6](https://arxiv.org/html/2103.10455v2) | Tests 9, 27, and 81 frames; longer context improves its reported Human3.6M result. It predicts the center frame. |
| [MixSTE, Table 7](https://arxiv.org/html/2203.00859v4) | At fixed depth/width, MPJPE is 45.1/42.7/40.9/41.8 mm for 27/81/243/300 frames. Longer is not monotonically better. |
| [MotionBERT, Section 4.1](https://arxiv.org/html/2210.06551v4) | Uses 243-frame sequences for its main pretraining configuration. |
| [AthletePose3D, Sections 3.2 and 4.2](https://arxiv.org/html/2503.07499v3) | Uses 81-frame 3D models, motivated by shorter sports recordings. This is a setting used in that study, not an optimal-window ablation. |

**Planning direction accepted as D20 on 2026-11-29:** profile 27 frames as a small initial check and 81 as the first serious context candidate. Longer context is an early possible experiment (E06); 243 remains a proposed extension conditional on measured cost and evidence. This refines earlier illustrative 30/60-frame examples. Neither odd lengths nor powers of three are required by our many-to-many transformer.

Compare elapsed time as well as frame count. At native sampling, the first-to-last timestamp span of 81 frames is `(81-1)/fps`: 1.33 s at 60 FPS, 0.89 s at 90 FPS, and 0.67 s at 120 FPS. At fixed J, moving from 81 to 243 frames multiplies full-attention score counts by nine per head and operation. This does not imply nine times the total training cost. The reference models use structured attention, so their feasible windows cannot be transferred to full joint-time attention without profiling.

### P08 — Full joint comparison and output-skeleton alternatives

**Discussion correction on 2026-11-29:** the user challenged the earlier 12-joint recommendation and requested the full architecture and joint inventory. Twelve body joints remain one candidate, not the selected or uniquely preferred skeleton. Missing 3D supervision does not require discarding a detected 2D input. A target point without a directly corresponding 2D observation can still be learned from the full pose when its 3D label exists. A missing slot in an export does not establish absence from the raw dataset.

The following table lists every point in the two 17-joint layouts under discussion. Indices are zero-based; left/right refer to the person. The detector column describes the proposed COCO-trained ViTPose checkpoint, not every possible ViTPose model. SportsPose uses the same COCO point definitions. AP3D columns describe its published conversion code, not a per-frame completeness audit. A dash means no such slot; `empty` means the slot exists but has no marker definition. H36M here names the reduced skeleton convention, not an additional training dataset.

| Landmark | ViTPose 2D / SportsPose 3D COCO index | AP3D COCO-style projection export | AP3D H36M-style 3D export | Correspondence |
| --- | --- | --- | --- | --- |
| Nose | 0 | 0: proxy, not a literal nose target | No direct nose definition | Anatomical mismatch; see head-region notes below. |
| Left eye | 1 | 1: empty | — | Missing from AP3D exports. |
| Right eye | 2 | 2: empty | — | Missing from AP3D exports. |
| Left ear | 3 | 3: empty | — | Missing from exports; raw marker inventory includes LEAR. |
| Right ear | 4 | 4: empty | — | Missing from exports; raw marker inventory includes REAR. |
| Left shoulder | 5 | 5 | 11 | Shared body-joint identity. |
| Right shoulder | 6 | 6 | 14 | Shared body-joint identity. |
| Left elbow | 7 | 7 | 12 | Shared body-joint identity. |
| Right elbow | 8 | 8 | 15 | Shared body-joint identity. |
| Left wrist | 9 | 9 | 13 | Shared body-joint identity. |
| Right wrist | 10 | 10 | 16 | Shared body-joint identity. |
| Left hip | 11 | 11 | 4 | Shared body-joint identity. |
| Right hip | 12 | 12 | 1 | Shared body-joint identity. |
| Left knee | 13 | 13 | 5 | Shared body-joint identity. |
| Right knee | 14 | 14 | 2 | Shared body-joint identity. |
| Left ankle | 15 | 15 | 6 | Shared identity; some H36M metadata call this foot. AP3D uses ankle markers. |
| Right ankle | 16 | 16 | 3 | Shared identity; some H36M metadata call this foot. AP3D uses ankle markers. |
| Pelvis / root | — | — | 0 | No dedicated COCO slot. |
| Spine / torso point | — | — | 7 | No dedicated COCO slot. |
| Thorax / chest point | — | — | 8 | No dedicated COCO slot. |
| Neck-base / neck-region point | — | — | 9 | No dedicated COCO slot; naming varies across H36M implementations. |
| Head point | — | — | 10 | No dedicated COCO slot; not equivalent to nose or an eye/ear. |

Sources: [detector keypoint configuration](https://huggingface.co/usyd-community/vitpose-base-simple/blob/main/config.json), [SportsPose Section 3.1](https://arxiv.org/html/2304.01865v1), [AP3D rig definitions](https://github.com/calvinyeungck/AthletePose3D/blob/main/utils/rig.json), [AP3D mapping function](https://github.com/calvinyeungck/AthletePose3D/blob/main/utils/mapping.py), and [MMPose's reduced H36M names](https://github.com/open-mmlab/mmpose/blob/main/configs/_base_/datasets/h36m.py).

**Head-region and raw-data details:** AP3D's [demo](https://github.com/calvinyeungck/AthletePose3D/blob/main/utils/demo.py) selects `_RM` mappings for running and non-RM mappings for other sports. In the non-RM rig, COCO slot 0 and H36M slot 9 both average CLAV and Nasion. In the running rig, COCO slot 0 instead equals the H36M slot 10 formula, averaging left shoulder, right shoulder, and four copies of Vertex. Neither is a literal COCO nose-tip measurement. The raw `ORIGINAL` inventory also lists LEAR, REAR, Nasion, EARC, BHED, and Vertex. Inspect each recording's `keypoint_name` metadata and valid coordinates before claiming availability or equivalence; inventory entries do not guarantee all recordings have those markers. The table is the full comparison of the compact skeletons, not a claim that AP3D's larger raw marker inventory contains only these points.

The 12 body-joint formulas match between AP3D's own COCO and H36M exports, within each rig variant. That is an exact correspondence between those exports, not proof that a surface-marker-derived point equals the COCO visual joint center used by the detector or SportsPose.

**Earlier alternatives and their status after D21:** the table preserves the previous discussion; expanding outputs beyond detector landmarks is no longer an active initial proposal.

| Option | Input and output | Benefit / unresolved issue |
| --- | --- | --- |
| Keep all input evidence; predict shared body joints | 17 COCO inputs → 12 body outputs | Facial detections can provide orientation context; a simpler common output set, but no predicted head/torso landmarks. |
| Predict the H36M-style body skeleton | 17 COCO inputs → 17 H36M-style outputs with a learned joint readout | **Set aside by D21:** adds torso landmarks outside the detector output schema. Retained as discussion history, not an initial recommendation. |
| Keep dataset-native outputs | Shared encoder with an AP3D head and a SportsPose head | **Set aside for the initial design:** expanded dataset-native skeletons conflict with D21's direction and add bookkeeping. |
| Recover compatible targets from raw markers | Output schema follows retained detector points or an explicitly defined aggregate | Still relevant under D21. May recover labels omitted by compact exports without adding new input landmarks; see P10. Raw availability and anatomical correspondence require inspection. |

As a general learning observation, a supervised output can be learned without a matching input token. D21 sets that expansion aside for this project's initial design. No skeleton in this table is adopted; P10 records the user's preferred direction.

| Situation | Proposed treatment |
| --- | --- |
| Same landmark, different index | Reorder with an explicit source-to-model mapping. |
| Deliberately defined virtual point | Derive it consistently and label it as derived. A midpoint of the two hips is a possible root, not automatically identical to a dataset's pelvis marker. |
| Valid 3D target but no direct 2D input landmark | Technically learnable with an appropriate readout, but adding that landmark is outside D21's initial scope. |
| No valid 3D target in any selected training source | Omit that supervised output or discuss an additional source of supervision; do not invent an anatomical target by interpolation. |
| Occasionally missing 3D label for a retained joint | Exclude that target from MSE and reporting with a validity mask; normalize by the valid count, not the padded tensor size. |

Propose a hip-midpoint root computed from valid left/right 3D hip targets, with predictions centered by the same definition. This defines a coordinate origin, not an extra detector token or supervised output. Root choice and treatment of missing hips still require agreement. The earlier torso-visualization midpoint suggestion remains unadopted; P10 discusses adding a head only through aggregation of existing facial detections.

Target validity is separate from 2D detection confidence. A low-confidence 2D detection may still have a valid 3D target and provide a useful supervised example. Basic target masking does not add a learned occlusion or uncertainty mechanism. Keep the evaluated joint set fixed across models and report label coverage; do not omit difficult but valid targets based on a model's predictions. Never represent a missing target as a true zero coordinate.

Direct supervised learning remains the proposed initial training route, now constrained by D21 to existing detector landmarks or an agreed aggregation. Pretraining is a separate experiment (P09), and does not resolve what anatomical point a coordinate is meant to represent.

### P09 — Data sufficiency and possible later pretraining

These are source observations and proposals, not project findings:

| Data source | Published scale before our split/filtering | Relevance |
| --- | --- | --- |
| [AthletePose3D](https://arxiv.org/html/2503.07499v3) | About 165,000 3D postures, 8 athletes, and 1.3 million camera frames. | The paper includes AP3D-only training, supporting a direct supervised starting point. Its 3D benchmark uses ground-truth 2D inputs. |
| [SportsPose](https://arxiv.org/html/2304.01865v1) | More than 176,000 3D poses from 24 subjects. | Additional labeled motion, but its training versus untouched external-test role is still unresolved. |

Temporal neighbors, overlapping windows, and synchronized views are correlated. Camera-frame totals are not counts of independent motions, and full-release totals are not training-set sizes. Inspect unique performances, athletes, clip lengths, valid labels, and split membership before estimating usable examples. The available evidence supports trying a modest supervised model; it does not guarantee generalization or establish a minimum sufficient dataset size.

For a concrete literature comparison, AthletePose3D Table 4 reports TCPFormer at 98.77 mm MPJPE with AP3D-only training versus 98.26 mm after Human3.6M training followed by AP3D fine-tuning. These validation results use ground-truth 2D inputs and a different model/protocol. They do not predict our detector-input accuracy or prove pretraining unnecessary generally.

**Distinguish training strategies:**

- Direct supervision: initialize our reconstruction model and train on paired detected 2D and valid 3D labels. This is the proposed initial route; a separate pretraining stage is not required by the task.
- Self-supervised 2D pretraining: hide or corrupt detected joints and reconstruct their original 2D values, then fine-tune on 3D labels. No manual 3D labels are required for the first stage, but detector outputs are noisy targets; learning 2D motion structure alone does not identify metric depth. It still requires a joint contract.
- 3D-informed pretraining: project available 3D motion into 2D and train recovery, possibly followed by detector-input fine-tuning. This uses 3D supervision and brings additional data, projection, corruption, and compute choices.

[MotionBERT, Sections 3.3 and 4.2](https://arxiv.org/html/2210.06551v4) combines 3D-supervised lifting from Human3.6M/AMASS with 2D reprojection supervision on PoseTrack/InstaVariety. It is not evidence that unlabeled monocular video alone supplies unique 3D targets. A reprojection objective alone leaves depth ambiguity; stronger supervision or assumptions are needed.

**Possible later experiment, not an adopted stage:** compare training from initialization against self-supervised pretraining followed by 3D fine-tuning, after the direct supervised model works. Count pretraining in the compute budget and give the direct-training control comparable total compute. Use only training-eligible data for either stage. An external-test SportsPose partition cannot also be used for pretraining while remaining untouched. No additional datasets, pretrained reconstruction weights, or pretraining objectives are adopted here.

### P10 — Existing relabeling work, partial supervision, and a compact head

**Direction clarified on 2026-11-29:** D21 fixes the detector-output-first scope. The user suggested treating unavailable labels as partial observations and combining unneeded facial detail into one head point. Exact masking and aggregation remain proposals; neither a 13-point schema nor a head definition is adopted.

**Source research on 2026-11-29, not model experimental findings:** checked the official conversion code and issue discussion, the related FS-Jump3D mapping, existing head-aggregation code, and downstream reuse. No verified public release was located that fills AthletePose3D's missing facial labels or supplies a consistently defined head label matching an aggregate of our proposed detector's facial points. This is a bounded search result, not proof that no such release exists. Raw recording arrays had not been inspected at that stage; A01 subsequently inspected five clips on 2026-11-30 and found finite left/right tragion markers in every sampled frame, including running. In sampled skating/discus arrays, these exactly match the LEAR/REAR aliases. The fixed ear-midpoint head was subsequently adopted in D25 and exercised in E01.

| Existing work | What was verified | What it provides for us |
| --- | --- | --- |
| [AthletePose3D author clarification](https://github.com/calvinyeungck/AthletePose3D/issues/3#issuecomment-2893691818) | Their 2D estimator training retained a 17-keypoint head, gave excluded points placeholder coordinates with zero loss weight, and evaluated the twelve body points. | Direct precedent for partial-label supervision. This concerns their 2D estimator, not a new release of recovered 3D targets. |
| [AthletePose3D rig](https://github.com/calvinyeungck/AthletePose3D/blob/main/utils/rig.json), [mapping code](https://github.com/calvinyeungck/AthletePose3D/blob/main/utils/mapping.py), and related [FS-Jump3D rig](https://github.com/ryota-skating/FS-Jump3D/blob/main/utils/rig.json) | Existing raw-marker-to-skeleton conversions; raw inventories include LEAR and REAR despite empty ear slots in AP3D's compact COCO export. | A concrete recovery lead. Verify recording-level names, validity, anatomical placement, and running versus other rigs before deriving labels. The inventory alone is not a completed relabeling. |
| [MotionBERT action-data conversion](https://github.com/Walter0807/MotionBERT/blob/main/lib/data/dataset_action.py) | Its `coco2h36m` function defines the head slot using the mean of the two COCO eye points. | Existing facial-aggregation precedent. This is a conversion in its action-data pipeline, not evidence that eye midpoint equals AP3D's mocap head point or that it supplies missing 3D labels. |
| [Sports-model harmonization study, Section II-A/Table II](https://d2j16w31g89z0j.cloudfront.net/site/ispacs2026/abs/SS-V/SS-V-2_1571324008.pdf) | Maps several estimator skeletons for AP3D comparison and excludes unsupported spine, thorax, neck, and head points from joint evaluation. | Others encounter the same correspondence problem, but this work does not recover the missing labels. |
| [Independent AP3D/TCPFormer reproduction](https://github.com/Melody-Taiwan/athletepose3d-tcpformer-reproduction) | Reports camera-resolution and split-handling corrections to the public protocol. | Useful preprocessing-audit evidence, separate from landmark relabeling. Treat its reported results as that author's observations until checked against our selected release. |

Other leads did not yield a verified usable label release: [FAB's training instructions](https://github.com/noahcao/FAB/blob/main/docs/training.md) mention AP3D but explicitly exclude the tools that generated their training labels; the inspected [SAM 3D Body data catalog](https://github.com/facebookresearch/sam-3d-body/blob/main/data/README.md) does not list AP3D. A [SmoothNet integration paper](https://www.nature.com/articles/s41598-026-54621-x) points to supplementary materials, but those materials could not be inspected, so no claim of usable relabeled annotations follows from that lead.

**Proposed partial-supervision contract:** preserve actual detected inputs and maintain a separate 3D target-validity flag. A missing annotation is not evidence that the detector failed.

| Situation | Proposed behavior |
| --- | --- |
| 2D detection and corresponding 3D target available | Use the detected coordinates/confidence and supervise that output. |
| 2D detection available, 3D target missing | Retain useful input evidence; exclude only that target from the supervised loss and metric. |
| 2D detection weak or absent, 3D target available | Retain the valid supervision; input representation of absent detections still needs a basic rule. Low confidence alone should not erase a valid target. |
| A joint has correct 3D labels in some training examples | Learn from those examples; recovery elsewhere is an empirical generalization question. |
| A joint never has correct 3D labels in the training set | Masking alone provides no direct target for learning its 3D position. Seek compatible recovered labels or an allowed training source, or discuss dropping that output. Self-supervised 2D pretraining does not supply metric 3D truth. |

For position loss, the proposed implementation-level definition remains a mean over **valid targets only**: `sum_valid(||prediction - target||^2) / (3 * number_valid)`. Skip an all-invalid supervision contribution. Invalid placeholders must be excluded before arithmetic; zero times NaN is still NaN. Keep input confidence and target validity separate; do not introduce confidence-weighted losses by implication. Later velocity terms require valid endpoints and timestamps. Report coverage alongside errors.

**Learning clarification: what masking does to training.** For a masked joint observation, the position objective has zero derivative with respect to that final output coordinate. It does not penalize a wrong prediction for that joint in that example. The retained input token can nevertheless influence other, supervised outputs through attention; their errors train the shared encoder to use that input. Shared regression weights can also change from supervised joints, so the masked joint's prediction is not necessarily frozen. The frozen 2D estimator remains unchanged. Thus, retaining an input can help reconstruction without supplying direct supervision for its own 3D position. Labels for that joint in other examples supply the missing direct signal. If it is never labeled, useful context or shared weights alone do not establish reliable 3D reconstruction of that point. Normalizing over the valid count avoids mechanically reducing the average loss merely because labels are absent; it does not replace the lost supervision. This is an explanation of the proposed objective, not a project finding or a newly approved loss specification.

Follow-up clarification on 2026-11-30: the user's description of coupling through attention is correct. The numerical detector input is fixed; it is the trainable feature projection, contextual representation, and attention parameters processing it that can receive gradients through supervised outputs. The frozen detector itself is not trained. Full attention allows that coupling directly; factorized attention propagates it through the relevant spatial/temporal blocks.

**Head definition adopted in D25; initial rationale:** twelve body points plus one head aggregate gives `J=13`, with thirteen input tokens and thirteen 3D outputs per frame. For these particular data, the midpoint of the two ears is a promising candidate because both the COCO detector and AP3D's raw marker inventory name ears. This is our inference from source definitions, not a validated correspondence. SportsPose's COCO labels may offer corresponding supervision if its training role is agreed; data reserved for external testing cannot supply training targets.

- Define the 2D aggregate from a fixed set, e.g. `(left_ear + right_ear)/2`, and seek the corresponding 3D ear midpoint. Inspect marker placement and projection consistency; the midpoint of two perspective projections is only approximately the projection of their 3D midpoint.
- Verify raw ear availability separately for each sport/recording. Missing ears may make that head target invalid for some clips. Existing AP3D H36M head formulas are not automatically equivalent to this aggregate.
- Avoid an average over whichever facial points happen to be visible: changing membership changes the point's anatomical meaning. The aggregate's confidence and behavior when a component detection is absent remain open.
- The user does not need individual facial outputs. Alternatives are retaining the existing nose as a proxy with genuinely corresponding labels, or another explicitly defined facial aggregate; none should silently inherit an incompatible head target.

**Recommendation refined and subsequently adopted on 2026-11-30 (D25):** use one ear-midpoint head token and target: 2D input is the fixed 50:50 mean of the detector's left/right ears; the 3D target is the mean of released `L_Tragion`/`R_Tragion`, transformed into the agreed camera/root frame. This gives twelve body points plus one head. Keep the geometric midpoint fixed when confidence changes; do not switch to nose, eyes, or one visible ear frame by frame. Low input confidence and missing target supervision remain separate cases. Aggregate confidence and true missing-detection handling remain unresolved.

A01's [head-geometry follow-up](analysis/data_audit_2026-11-30/head_midpoint_check.json) found that the 3D midpoint matches the sampled skating/discus `EARC` values to stored numerical precision. Across the 1,119 frame-views, averaging ideal projected ear points versus projecting their 3D midpoint differs by at most 0.353 pixels. This tests geometry only, not actual detector accuracy or anatomical correspondence. Ear separation is almost exactly 160.8 mm across the samples, which suggests a shared model convention rather than independent physical measurements. The [original skating dataset](https://github.com/ryota-skating/FS-Jump3D/blob/main/README.md) confirms markerless Theia3D capture; full-release/raw landmarks must not be described as necessarily measured physical markers. Before training, inspect actual detector ear predictions against the released head-region labels. The current slot-0 proxy, nose/nasion, and an all-face average are not interchangeable definitions. One head point represents location, not head orientation.

The first small recording-level audit is now A01. Discuss its observed marker availability, label shapes, rotation requirements, and remaining head/masking choices before implementing a training data path. E01 subsequently implemented the detected-input/target path and full-attention reconstructor; its bounded learning result is recorded separately below. No pseudo-label generation is used. Multiview triangulation remains an unadopted fallback rather than a prerequisite for these sampled ear-region points.

### P11 — Readiness for a bounded first pilot

**Proposed on 2026-11-29:** move toward an initial full-attention pilot once the immediate data contract and a small run specification have been discussed. The user asked whether anything still blocks experimentation; this question does not itself adopt unresolved settings or authorize implementation. No further broad architecture search is needed before this pilot.

| Required before the relevant step | Bounded work / discussion | What can wait |
| --- | --- | --- |
| Data preparation | Inspect a small selected-data sample: synchronized frames and labels, body-joint correspondence, raw head/ear availability, camera coordinates, units, timestamps, and validity. Discuss the initial retained/aggregated points, root, normalization, and missing-data rules. | Recovering every label or supporting every recording. A valid pilot subset is acceptable if its limitations are recorded; do not silently switch to a body-only output schema. |
| Detector extraction and model implementation | Confirm the exact frozen detector checkpoint/crops and write the first-run configuration. Starting proposal: full attention, T=27, four blocks, D=128, four heads, feedforward expansion four, pre-normalization, and a shared coordinate head. Joint/time encodings, optimizer, learning rate, batch size, and stopping rule still need a brief selection discussion. | Selecting optimal hyperparameters, implementing the other attention variants, or adding velocity supervision. Four blocks and the 27-frame cost-check direction are already agreed. |
| Validation or reported accuracy | Assign entire performances, including synchronized views, to one partition before windowing. Use training-eligible clips for the overfit check and keep validation/test examples separate. | Final repeat counts and the full cross-dataset evaluation plan. A tiny training-subset result is a correctness/optimization check, not evidence of generalization. |
| Substantial GPU allocation | Apply D19 to the proposed shape: check trainable size, finite loss/gradients, ability to reduce training error on a few clips, peak memory, throughput, and estimated run cost. Record configuration/data provenance through the agreed W&B workflow. | A large infrastructure setup, exhaustive sweeps, and scaling claims. No paid allocation is approved by this proposal. |

**Proposed first pilot question:** can the independently implemented full-attention model learn the verified detected-2D-to-3D mapping on a tiny training subset at T=27, and what does that configuration cost? Inspect reconstructions alongside loss and label coverage. This does not test generalization or establish the best attention arrangement. If the pilot is informative and the D19 review supports it, discuss the 81-frame validation run next. The MLP remains optional and is not a prerequisite.

## Proposed roadmap

These phases describe research scope and proposed completion evidence, not an automatic sequence of runs. D22 requires selecting only the next experiment after reviewing current evidence. Discuss the relevant choices before implementation; resolve only what the next experiment needs. D23 requires a local benchmark before each run. No training-time estimate is established yet.

### Phase 0 — Inspect the selected data and specify the first experiment

- [ ] Inspect the selected AthletePose3D and SportsPose releases, starting from the earlier AthletePose3D-first working plan.
- [ ] Record access/license, download size, independent subjects, annotation method, joint definitions, calibration, native frame rates, and splits.
- [x] Inspect an initial sample of clips/annotations: A01 covers five views, 1,119 frame-views, three motion domains, missing facial slots, overlapping joints, image boundaries, and a rotated camera. This does not complete a release-wide audit.
- [x] Agree the fixed ear-midpoint head using A01's recovered raw ear-region labels (D25).
- [x] Inspect actual frozen detections against labels on E01's clip; visible errors remain. Broader coverage is still needed.
- [x] Select and pin E01's frozen estimator/crop pipeline; cache actual detected coordinates/confidence.
- [x] Record E01's concrete pilot data, coordinate MSE, training-clip evaluation, and training recipe.
- [x] Record D25/D26 and the authorized bounded E01 implementation scope.

**Proposed completion evidence:** accessible selected data and the identified estimator checkpoint, an explicit joint/coordinate contract, a leakage-aware split plan, and a reviewed first-model specification.

### Phase 1 — Establish a working reconstruction transformer

- [x] Resolve E01's pilot configuration after the encoding discussion and instruction to start; preserve four blocks and the 27-frame check.
- [x] Implement the data path, independent E01 transformer, masked coordinate MSE, window averaging, and local animation. E00 remains optional.
- [x] Verify E01 synchronization, camera/root conversion, mapping, units, validity, checkpoint reload, and overlapping-window evaluation.
- [ ] Improve the rough tiny-subset fit beyond E01's 93.0 mm coordinate RMSE before broader comparisons; the initial model learns but convergence is untested.
- [x] Profile, train, and inspect E01's training-clip reconstruction as an animated skeleton.
- [ ] Evaluate held-out performances under a reviewed split protocol.
- [ ] Record position and velocity errors, runtime, memory, parameter count, cost, and visible failure modes.

**Proposed completion evidence:** reproducible video-to-3D output, a credible first-model evaluation, and an animation with correct joint connectivity, axes, and timing. A working model need not meet a numerical accuracy threshold that we have not yet agreed.

### Phase 2 — Compare spatiotemporal attention structures

- [ ] Discuss Q06–Q08 and draw the tensor shapes and information flow for all three arrangements before coding their remaining variants.
- [ ] Apply D19 to each experiment and agree how to compare capacity and training effort; equal nominal layer counts need not mean equal parameter counts or compute.
- [ ] After reviewing the current experiment, select the next attention arrangement and independently implement/profile only that comparison. E02 and E05 remain candidates within the agreed study.
- [ ] Verify that all three preserve temporal resolution, emit 3D coordinates per frame, and use bidirectional temporal attention. A staged design must retain many-to-many output rather than copy a reference paper's center-frame head.
- [ ] Benchmark each proposed run on the Mac, execute the selected run, and review its evidence before choosing a subsequent position-only experiment.
- [ ] Compare the three attention arrangements, and E00 only if adopted; document accuracy/cost tradeoffs and failure modes.

**Proposed completion evidence:** three attention arrangements evaluated under a shared protocol, with measured costs and a clear account of remaining confounders. If full attention exceeds the budget, discuss a smaller shared configuration before changing the comparison.

### Phase 3 — Isolate the effect of velocity supervision

- [ ] Discuss and record the exact velocity definition, loss weight, units, valid adjacent-frame pairs, and tuning scope.
- [ ] Agree which architecture(s) receive the velocity ablation within the budget. E03/E04 remain proposed comparisons; add a staged-architecture variant only if included in that allocation.
- [ ] Conduct one selected velocity run against its position-only counterpart with the architecture and other training choices held fixed, then review it before selecting another.
- [ ] Evaluate both position and velocity accuracy; inspect fast-motion segments and temporal boundaries.
- [ ] Check whether apparent smoothness corresponds to accurate motion, including peaks and timing.

**Proposed completion evidence:** a controlled account of what velocity supervision changes, including tradeoffs or null results. No derivative head or hard kinematic constraint is introduced.

### Phase 4 — Assess generalization and consolidate learning

- [ ] Evaluate the generalization setting chosen in Phase 0; make any limits imposed by dataset size or joint compatibility explicit.
- [ ] Repeat the most informative comparisons with additional seeds as the remaining budget permits; agree the repeat count before final comparisons.
- [ ] Summarize architecture, supervision, accuracy, cost, and generalization results with links to run artifacts.
- [ ] Discuss whether evidence justifies revisiting deferred features or proposing a novel extension.

**Proposed completion evidence:** a reproducible initial study, a documented working model, and an evidence-backed next research question. Novelty is not required to complete this stage.

## Experiment plan

The core study compares three attention arrangements, with full attention proposed first. **This table is a candidate list, not a run queue.** Under D22, only one experiment is active and each result informs the next selection. The MLP is optional, and velocity-run allocation remains proposed. Existing IDs are preserved; E05 restores the staged arrangement omitted from the handoff-derived roadmap. An experiment may contain serial benchmark, training, and evaluation runs, each with its own recorded outcome. E10 was assigned after E00–E09 were reserved for candidates; it is not the tenth executed experiment. Use descriptive run names in W&B while retaining stable IDs.

| ID | Model | Supervision | Primary comparison | Status |
| --- | --- | --- | --- | --- |
| E00 | Per-frame MLP | Position only | Optional non-temporal reference. | Optional; under discussion; not run |
| E01 | Full spatiotemporal attention | Position only | Local feasibility and one-clip learning check. | Completed at 500 and 5,000 updates: [comparison](experiments/E01/COMPARISON_500_5000.md); 92.99→26.69 mm training-clip RMSE, no held-out evidence |
| E10 | Full AthletePose3D baseline, same 27-frame full-attention model | Position only | Learn and evaluate beyond the one-clip fitting check, with the agreed supplied split policy. | Run 1 is active: [W&B](https://forge.coreweave.com/wandb/nathanteverett/3d-reconstruction/runs/ba9b8d61). Complete cache verified; recipe D33–D34 is frozen in its input Artifact. [Plan](experiments/E10/PLAN.md) |
| E02 | Factorized alternating spatial/temporal attention | Position only | E01: accuracy and computational tradeoffs. | Candidate; select after reviewing prior evidence |
| E05 | Staged spatial encoding followed by temporal encoding | Position only | E01/E02: effect of separating stages rather than alternating. | Candidate within the core study; not queued |
| E03 | Same full-attention configuration as E01 | Position + velocity | E01: effect of velocity supervision. | Candidate; select after position-only evidence |
| E04 | Same factorized configuration as E02 | Position + velocity | E02: effect of velocity supervision. | Candidate; select after position-only evidence |

### Serial experiment workflow and plan versions

**Agreed direction: D22–D24. Proposed lightweight organization:**

1. Keep `ROADMAP.md` as the current decision record and candidate list. Give only the next experiment a detailed editable plan, starting with [E01](experiments/E01/PLAN.md). Do not build the later experiments in advance.
2. Before each run, capture the discussed experiment plan, the relevant roadmap snapshot, resolved configuration, and code revision or source snapshot in versioned W&B Artifacts. Record data/split/detector artifact references and seed. Link the run to exact input versions; a moving `latest` alias alone is insufficient to reproduce a past run.
3. Group runs by experiment ID and distinguish benchmark, training, and evaluation. Assign separate run identities to new attempts; label failures and changes rather than silently replacing their records. Model/data/protocol changes require a new recorded configuration/plan version, even if they remain within E01.
4. Benchmark the intended configuration on the Mac before substantial training. Review timing, memory, numerical behavior, and estimated total duration. Keep training local where practical; discuss cloud only when measured limitations justify it, using the 8–12 hour preference and fallback budget.
5. Use W&B charts for loss, validation RMSE when available, throughput, and measured memory; include label coverage and representative reconstruction animations. Save the checkpoint, metrics, and a short result interpretation as linked outputs. A benchmark does not stand in for an accuracy result.
6. Review the result, including failures and confounders. Record what it supports, what remains unknown, and the reason for revising E01 or selecting the next experiment. Preserve the prior run's plan snapshot; update only the working documents and new artifact versions.

W&B supports [run grouping and job types](https://github.com/wandb/docs/blob/main/models/runs/grouping.mdx) and [tracked artifact inputs](https://github.com/wandb/docs/blob/main/models/artifacts/download-and-use-an-artifact.mdx). The organization above uses those existing capabilities; no separate experiment platform is proposed. W&B setup is complete at [nathanteverett/3d-reconstruction](https://forge.coreweave.com/wandb/nathanteverett/3d-reconstruction); E01 preparation and pilot runs have synced versioned artifacts.

**Local environment observation, 2026-11-30:** the Mac reports Apple M1, eight CPU cores, eight GPU cores, and 16 GB memory. The shell-resolved Python is 3.9.6 and does not have PyTorch, W&B, or NumPy installed. No project environment or Git repository was found. These are read-only environment observations, not a model benchmark; another environment may exist elsewhere. Verify a suitable project environment and actual MPS availability before benchmarking. For reliable accelerator timings, account for asynchronous execution; [PyTorch documents MPS synchronization and memory counters](https://docs.pytorch.org/docs/main/mps.html). Record the memory metric actually measured instead of calling a sampled value an exact peak.

**User preferences recovered for setup:** the user identified the `Yourcology is Mycology/mushroom-id` context. Its local project is `/Users/nathan/Mushroom-identification`; saved experiment run links identify the existing W&B account as `nathanteverett`, with a previous [mushroom experiment project](https://forge.coreweave.com/wandb/nathanteverett/fungitastic-mini-experiment-1). Verified E01 destination: `nathanteverett/3d-reconstruction`. Authentication and project creation succeeded; preparation and pilot runs completed. The local runtime preference is answered: overnight, roughly 8–12 hours. No credentials were copied into this project.

### Capacity, capability, and cost review before each experiment

**Agreed requirement (D19); proposed record format:** write a short experiment brief in the roadmap or linked W&B configuration before allocating each run:

1. **Question and comparison:** name the baseline, variable being changed, and conditions held fixed. Specify whether the comparison isolates attention structure or asks what performs best under a compute allowance.
2. **Capacity and context:** record joint count, frames and elapsed time, width, depth, heads, feedforward size, and trainable parameters. Explain why this setting can plausibly answer the question.
3. **Learning evidence:** review existing training/validation curves and optimization behavior. Use an agreed small pilot when evidence is absent; high training error alone does not distinguish inadequate capacity from optimization or data errors. Do not equate fitting a tiny subset with generalization.
4. **Feasibility:** start each run with a local Mac benchmark at the relevant shape to estimate memory, throughput, training/evaluation duration, and any justified cloud cost. Prior measurements provide context but do not replace D23's local check. Include examples/valid frames seen and update counts, since changing T changes supervision per batch.
5. **Decision and limits:** state the proposed run allocation, what would make the result informative, and which conclusions it cannot support. Review afterward before selecting the next experiment. No broad capacity sweep is required before every run.

Propose two explicitly distinct comparisons: shared width/depth/context for isolating attention structure, and separately tuned configurations within an equal total compute allowance for practical performance. Do not shrink only full attention to fit memory and then describe the result as isolating attention alone. Exact matching and tuning allocations remain Q10/Q11 decisions.

### Possible experiments

Candidates for discussion, not a commitment to run every row. Only E01 has run. Longer context is an agreed early priority (D20); every selected run receives the D19 review.

| ID | Candidate | What it tests | Controls / selection condition |
| --- | --- | --- | --- |
| E06 | Longer context: 27 vs 81 frames first; 243 if justified | Whether additional elapsed context improves position/velocity accuracy enough to justify its cost. | Early follow-up once a model works. Initialize and train a fresh reconstructor at each context length (D26). Keep architecture and capacity fixed for a context-only comparison; hold native sampling, evaluation frames, and training exposure accountable. Discuss clip-length eligibility, padding, and window aggregation so longer clips do not silently change the evaluated data. |
| E07 | Capacity expansion across attention arrangements | Whether gains or architecture rankings persist when width or depth increases. | Candidate changes: width 128→256 or depth 4→8, separately. Include a credible competing arrangement if making a ranking claim. Sizes, run count, repeats, and allocation remain proposed; a few points do not establish a scaling law. |
| E08 | Best configuration within an equal compute allowance | Whether a cheaper attention arrangement can use extra capacity/context to achieve better practical accuracy. | A different question from the controlled attention comparison. Count tuning and training costs; predeclare the allowance and keep test data out of selection. |
| E09 | Pretraining followed by supervised fine-tuning | Whether an additional representation-learning stage improves data efficiency or generalization. | Later, after direct supervision works. Discuss P09's objective, training-only data, and an equal-total-compute direct-training control. Does not replace joint mapping. |

### P01 — Try full attention as the first transformer experiment

**Status: proposed, revised 2026-11-30.** The user suggested full attention as an early experiment and asked whether its additional cost is worthwhile. E01 remains the first candidate with position-only supervision. The earlier suggested order of automatically proceeding to E02/E05 is superseded by D22: review each experiment before choosing the next. The original E00-first recommendation is also superseded; E00 remains optional. This entry adopts no additional architecture settings or implementation scope.

Motivation: full attention provides a conceptually direct reference model in which every joint-time token can access every other token. It lets us learn the basic encoder and regression path before adding the spatial/temporal separation, and provides evidence for whether factorization improves accuracy, efficiency, or generalization. More direct connections do not guarantee better predictions; the structure imposed by factorization may help learning with limited data.

For one token per joint per frame, the logical attention-score counts per head are `(T*J)^2` for one full attention operation and `T*J^2 + J*T^2` for one spatial/temporal pair. Their ratio is `T*J/(T+J)`.

| Illustrative frames T | Illustrative joints J | Tokens | Full score entries | Spatial + temporal score entries | Ratio |
| --- | --- | --- | --- | --- | --- |
| 30 | 17 | 510 | 260,100 | 23,970 | 10.85x |
| 60 | 17 | 1,020 | 1,040,400 | 78,540 | 13.25x |
| 120 | 17 | 2,040 | 4,161,600 | 279,480 | 14.89x |

These are calculated examples, not benchmark findings or selected hyperparameters. The ratio does not describe total training time, GPU cost, parameter count, or actual allocated memory. Projections, feedforward layers, block counts, batch size, and attention kernels also matter. Exact attention can reduce memory traffic through algorithms such as [FlashAttention](https://arxiv.org/abs/2205.14135); no kernel choice is made here.

Budget check now required by D19 for every experiment: choose context and capacity together, review learning evidence, profile relevant conditions, and estimate full-run cost before substantial training. Preserve budget for E02/E05 and the velocity ablation. The proposed controlled comparison uses the same context and capacity across arrangements; a longer-context factorized model answers the separate E08 question rather than isolating attention structure.

Proposed controls to discuss under Q10:

- Share dataset version, splits, detector outputs, joint mapping, normalization, evaluation code, and checkpoint-selection rules across comparisons.
- Use the same temporal context for the three transformer arrangements. If adopted, the MLP intentionally has no temporal context.
- An optional MLP-to-transformer comparison changes both model family and temporal context; it cannot by itself isolate the benefit of temporal information.
- Specify whether training effort is matched by examples, updates, or compute; report actual effort and parameter counts regardless. Consider a capacity-matched comparison only if it fits the budget.
- Keep the test set separate from model selection. Split before creating overlapping windows, and keep synchronized views of the same underlying performance in one partition.
- Treat ground-truth 2D inputs, if used for diagnosis, as a separately labeled condition rather than mixing them with detector-input results.
- Distinguish a new camera view from a new athlete or motion; report only the generalization conditions actually tested.

## Proposed evaluation details to resolve

Coordinate MSE training and coordinate RMSE reporting are agreed (D17). Additional metrics and detailed protocols below remain candidates for discussion.

| Dimension | Candidate measurement | Decisions still needed |
| --- | --- | --- |
| Reconstruction accuracy | Coordinate RMSE (agreed); additional mean per-joint position error proposed. | Evaluated joints, root inclusion, validity, units, aggregation; any alignment-based score should be separately labeled. |
| Velocity accuracy | Error between time-normalized finite differences of predicted and target positions. | Difference stencil, timestamps, valid pairs, units, and aggregation. With D07 this measures root-relative motion, not global athlete velocity. |
| Parameter count | Trainable reconstruction parameters; frozen detector reported separately. | Counting convention for architecture comparisons. |
| Computational cost | Training/inference time, peak memory, throughput, and actual GPU cost; operation counts if useful. | Hardware, precision, batch size, sequence length, timing procedure, and separation of detector cost from reconstruction cost. |
| Generalization | Error on a predeclared held-out subject, motion, view, or dataset setting. | Feasible setting, sample independence, compatible joints, and whether training data cover the target motions. |
| Qualitative behavior | Synchronized input and ball-and-stick animation; prediction/ground truth where available. | Representative clips, playback rate, camera display, and failure categories. |

Evaluation should account for padding and duplicated predictions from overlapping windows. Velocity must not be computed across clip boundaries, gaps, or unrelated samples. Any target smoothing or resampling must be discussed and documented because it changes the motion being evaluated.

## Proposed compute-budget practice

Budget constraint: approximately $100 as a cloud GPU fallback. **E01 used no cloud compute; the last E10 billing check reported $30 credits applied and $0.04 billed.** Local Mac training is preferred, with roughly 8–12 hours overnight acceptable before discussing cloud. Provider/rate selection is unnecessary until a local benchmark establishes a reason to consider cloud.

1. Complete data inspection and small correctness checks before substantial GPU use.
2. Apply D19 and D23 before every run: benchmark locally, record hardware/software, execution device, precision, workload, memory, throughput, and projected duration. Measure detector extraction separately from reconstruction training where applicable.
3. Prefer local execution when the measured configuration is practical. If it does not fit, is unsupported, or exceeds the user's acceptable duration, discuss measured limitations and alternatives before using cloud; do not automatically shrink model capacity and change the research question.
4. For any cloud proposal, estimate that one run's cost from the selected hardware/rate, including setup, evaluation, and a reasonable failure allowance. Keep the approximate $100 total fallback budget in view without committing to future runs in advance.
5. Log actual spend after each run and revise the remaining plan if estimates no longer fit. Reduce scope through discussion rather than silently changing experiment conditions.

Caching frozen detector outputs is a proposal to reduce repeated work; cache format and tooling are not selected.

## Research references and reading questions

These are reference material, not adopted implementations or model findings. Initial links checked on 2026-11-27; methods checked again on 2026-11-29. A01 inspected a small AthletePose3D raw-release sample on 2026-11-30; SportsPose arrays and the full AP3D prepared release remain uninspected.

| Reference | Reading focus for this project |
| --- | --- |
| [PoseFormer — ICCV 2021](https://arxiv.org/abs/2103.10455) | Understand spatial/temporal modeling and its center-frame prediction setup; discuss differences from our agreed many-to-many output. |
| [MixSTE — CVPR 2022](https://arxiv.org/abs/2203.00859) | Study alternating spatial/temporal attention and sequence-to-sequence reconstruction; derive tensor operations independently. |
| [MotionBERT — ICCV 2023](https://openaccess.thecvf.com/content/ICCV2023/html/Zhu_MotionBERT_A_Unified_Perspective_on_Learning_Human_Motion_Representations_ICCV_2023_paper.html) | Understand its motion encoder and pretraining framework; separate ideas worth studying from commitments appropriate to our budget. |
| [AthletePose3D — 2025](https://arxiv.org/abs/2503.07499) | Inspect athletic-motion coverage, annotations, access, splits, and kinematic evaluation. Check the corrected release: the paper records a camera-specific preprocessing erratum. |
| [SportsPose — 2023](https://arxiv.org/abs/2304.01865) | Inspect dynamic sports coverage, annotation quality, subject splits, joint compatibility, and access requirements. |

For each methods discussion, propose a short learning note: tensor shapes, attention axes, information available to one output joint, expected compute scaling, and the question the next experiment tests. Reference results must remain separate from our own findings.

## Data-audit findings

**A01 — 2026-11-30: five labeled AthletePose3D clips inspected.** See the [report and figures](analysis/data_audit_2026-11-30/REPORT.md), [measured summary](analysis/data_audit_2026-11-30/sample_audit.json), and [sample hashes/provenance](analysis/data_audit_2026-11-30/raw_sample_manifest.json).

- The sample has 1,119 frame-views, including two camera views of the same running motion. Video/label counts and frame rates match in all five pairs; this is not a sample of independent poses or proof that the full release is clean.
- The four COCO eye/ear slots are NaN throughout, while raw left/right tragion coordinates are finite. LEAR/REAR are exact aliases of those points in sampled skating/discus files; running uses the tragion names. This supports label recovery as a candidate, without adopting a head definition.
- `_coco.npy` contains 2D annotations; `_h36m.npy` contains 3D world coordinates. Raw marker lists have 55 or 142 entries and their order changes by file. Per-file metadata and camera/root conversion are required.
- A running view requires its recorded 90-degree coordinate rotation. One skating frame has 1.31-pixel shoulder separation despite 322.15 mm in 3D; another has a wrist 3.31 pixels from the last image column. These demonstrate challenging views and preprocessing requirements, not confirmed corrupt 3D annotations.
- The supplied slot-0 proxy differs from the raw ear midpoint by median distances of about 35–67 mm across the sampled clips. Treating these definitions as interchangeable would introduce inconsistent supervision.
- No sampled body-label NaNs or out-of-frame body points were found after applying the recorded rotation. No architecture or cleaning rule was adopted. A complete split/performance audit, detector inspection, and training contract remain open. SportsPose access requires a request to its authors; no request was sent.

**A02 — E10 preparation, 2026-12-01.** The [full metadata screen](experiments/E10/results/split_preparation.json) found no duplicate clip IDs or exact raw size/CRC duplicates crossing partitions. It flagged 91 repeated source-name keys across partitions, 87 with overlapping numerical frame ranges. Names may restart in each partition: these are provenance-review candidates, not proof of leakage. Split independence remains unverified; preserve the accepted ratio and inspect content/source identity before freezing training. The loader/sampler passed three correctness tests and all 759 pilot frames passed cache checks. A short [Mac benchmark](experiments/E10/results/mac_training_preparation_pilot.json) measured 35.86 ms/update (about 6 minutes/10,000 updates) and projects roughly 13.4 minutes for a stride-one full-validation forward pass, excluding stitching/metrics. Pilot data fit in RAM; full-set timing remains necessary. All benchmark weights were discarded.

## Model experimental findings

**F01 — E01, 2026-11-30.** [W&B pilot](https://forge.coreweave.com/wandb/nathanteverett/3d-reconstruction/runs/kezva7tn), [brief report](experiments/E01/REPORT.md), [exact metrics](experiments/E01/results/kezva7tn/metrics.json).

- **Observation:** on one 186-frame training clip, coordinate RMSE over unique frames after overlap averaging fell from 587.4 to 93.0 mm in 500 updates; a constant training-mean pose scores 213.0 mm. Head RMSE is 54.3 mm; wrists are the worst joints (129.1/150.1 mm). All 13 targets are available.
- **Cost:** 799,363 parameters; batch 4, T=27, J=13; mean synchronized step 39 ms; training/evaluation 20.6 s on M1 GPU. Step-boundary sampled GPU driver memory reached 145 MB (not a true peak). Frozen 2D extraction took 60.1 s. Cloud spend $0.
- **Checks:** four correctness tests passed. A separately reloaded saved checkpoint exactly reproduced predictions; all outputs finite and target hip-midpoint origin verified. Local animation shows recognizable but still inaccurate limbs.
- **Interpretation and limits:** pipeline/optimization feasibility is established for this small configuration. Loss is still falling. No held-out accuracy, seed variability, velocity-supervision benefit, scaling law, or attention ranking has been established. Label/detector definition differences remain.
- **Proposed next action at the time:** a longer run of the same 27-frame setup to test further optimization before changing context/capacity. Subsequently authorized and completed as F02 below. The planned context comparison remains fresh models at each length (D26).

Run inputs: `e01-plan:v0`, `e01-source:v1`, `e01-frontend:v0`, `e01-data-manifest:v0`; outputs `e01-reconstructor:v0`, `e01-results:v0`, all under `nathanteverett/3d-reconstruction`. Preserve these exact versions when the working roadmap changes.

**F02 — Longer optimization, 2026-11-30.** [5,000-update run](https://forge.coreweave.com/wandb/nathanteverett/3d-reconstruction/runs/byjg58al), [brief comparison](experiments/E01/COMPARISON_500_5000.md).

- Same 27-frame architecture, 799,363 parameters, initialization, cached inputs/targets, learning rate, optimizer, and sampling seed. Only stopping budget and later evaluation checkpoints changed. Update-500 weights/predictions exactly reproduce F01.
- Final coordinate RMSE: **92.99 → 26.69 mm** (71.3% lower); head: 54.28 → 21.65 mm; body: 95.51 → 27.07 mm. Runtime including evaluation: 20.6 → 191.2 seconds; $0 cloud spend. Every joint's coordinate RMSE improved.
- Error is nonmonotonic late in training: update 3,000 scores 24.79 mm, versus 26.69 at the fixed final update 5,000. Report the latter, not a selected best checkpoint. This supports additional optimization as a major contributor to the first run's error, without establishing a remaining error floor or generalization.
- Saved final checkpoint verified exactly; four correctness tests passed. W&B contains metrics, the interactive report, and small result files. Output Artifacts and checkpoint/detailed-history uploads stalled; verified local copies and hashes are retained. Logging-only recovery repeated no training. Preserve this upload limitation in the run record.
- Next action remains for discussion: inspect residual errors and consider broader training plus verified held-out evaluation. Do not automatically extend training, change the learning rate, or launch another context/attention experiment.

## Maintaining the decision and experiment record

After each substantive discussion or experiment:

1. Update the date and current stage.
2. Preserve status distinctions. Promote a proposal to **Agreed** only when the user agrees; record the rationale and discussion date.
3. Give new decisions stable IDs continuing after D24. Record the question, alternatives considered, chosen option, motivation, tradeoffs, and evidence or discussion source.
4. Mark superseded decisions with a link to the replacement; retain the earlier rationale rather than silently rewriting history.
5. Use the agreed W&B runs and Artifacts to link each run to its code revision/snapshot, configuration, dataset/split and detector versions, seed, training schedule, checkpoint, metrics, runtime, hardware, and cost. Keep local exportable manifests alongside the experiment artifacts.
6. Record negative and inconclusive findings as well as improvements. Update pending questions and remaining budget.
7. Mark milestones complete only when their agreed completion evidence exists.

### Change log

| Date | Change | Basis |
| --- | --- | --- |
| 2026-11-27 | Created roadmap; recorded D01–D11, constraints, open questions, proposed phases and experiments, and reference links. | User-provided planning summary. Motivations and workflow additions are explicitly provisional. No implementation or experiments performed. |
| 2026-11-27 | Recovered learning priorities from the referenced conversation; put conceptual architecture discussion before the next dataset discussion. | User requested continued discussion and clearer visual explanations. No architectural choices finalized. |
| 2026-11-27 | Added P01: prioritize full attention as the first transformer experiment; documented illustrative attention-score costs and a profiling checkpoint. | User proposed trying full attention early. Ordering remains proposed; arithmetic is not an experimental finding. |
| 2026-11-27 | Corrected overbroad open questions; recorded D12–D14, selected datasets and native rates, recovered three attention arrangements, and made E00 optional. Revised phases and P01 to remove the mandatory MLP-first step. | User clarified prior decisions and questioned the MLP. Earlier assistant suggestions are distinguished from user commitments; checkpoint identity remains a source-recovery gap. |
| 2026-11-27 | Recorded joint tokens (D15) and W&B/Artifacts (D16); added P02–P06 covering ViTPose-B, tensor shapes, model capacity, RMS/MSE, and grouped data splits. | User annotations and estimator-selection request. Estimator, dimensions, loss formula, and split assignments remain proposals; no implementation started. |
| 2026-11-27 | Adopted coordinate MSE/RMSE as D17; clarified feature channels and dataset joint schemas; added primary-source evidence for model capacity and temporal windows (P07). | User accepted the loss and requested evidence. Published ablations are separate from project findings; model size, window length, and final joint schema remain open. |
| 2026-11-29 | Recorded four initial blocks (D18), a capacity/capability/cost review before every experiment (D19), and the accepted context plan (D20). Added possible experiments E06–E09, prioritizing longer context. | User endorsed the starting depth and context direction while rejecting scaling conclusions from one small setting. Width, heads, exact layouts, and additional runs remain unresolved. |
| 2026-11-29 | Added P08's proposed 12-joint supervised starting point and P09's data/pretraining discussion; checked published dataset scale, label definitions, and MotionBERT's mixed supervision. | User asked how to handle incompatible joints and whether pretraining is needed/feasible. Skeleton, root, masking details, and pretraining remain proposals. No implementation or paid runs begun. |
| 2026-11-29 | Added an architecture diagram and complete compact-skeleton correspondence table; expanded P08 beyond the 12-joint suggestion and separated input/output joint axes. | User requested the full picture and challenged the narrowed options. Source inspection found rig-specific nose proxies and raw ear-marker inventory entries. Raw per-recording availability remains unverified; no new architecture choice adopted. |
| 2026-11-29 | Recorded detector-output-first scope as D21, set aside expanded H36M outputs, and added P10's research on existing conversions, partial-label supervision, and a possible 13-point body/head contract. Updated the diagram and Q04. | User permitted dropping detections, rejected adding new landmarks, requested existing relabeling work, and proposed facial aggregation. Author masking precedent and raw ear inventories are verified; matching recovered head labels, exact aggregation, and masking details remain unverified/proposed. No implementation begun. |
| 2026-11-29 | Explained direct versus indirect gradient flow under target masking in P10 and added P11's bounded first-pilot requirements. | User asked how omitted targets affect training and whether experimentation can begin. No unresolved architecture settings were adopted and no model implementation or runs started. |
| 2026-11-30 | Recorded serial evidence-driven experiments (D22), Mac-first benchmarking/local training (D23), and W&B plan/result versioning and visualization (D24). Added the E01 draft plan and removed automatic progression through later experiments. Recorded M1/16 GB environment observations. | User requested one experiment at a time and local training preference, then specified an 8–12 hour overnight tolerance and prior W&B project context. Architecture settings remain proposals; no model implementation, benchmark, cloud allocation, or W&B upload occurred. |
| 2026-11-30 | Completed A01's bounded inspection of actual labeled data; saved source samples/hashes, raw-value excerpts, measured diagnostics, and figures. Corrected the earlier ambiguity about COCO exports: inspected files contain 2D projections, not 3D targets. Updated E01's draft to revision 2. | User requested labeled examples and edge cases before assuming clean data. Finite raw ear-region points, NaN facial exports, per-file marker ordering, and a camera-rotation requirement are observed in this sample. No model training or architecture selection occurred. |
| 2026-11-30 | Refined the head recommendation to a fixed ear midpoint and recorded A01's projection/EARC checks plus markerless-label provenance. | User asked for head-position suggestions. Ideal projection mismatch is under 0.36 px in the sample; actual detector correspondence remains untested. Head definition remains proposed, with no architecture decision adopted. |
| 2026-11-30 | Adopted the fixed ear-midpoint head (D25) and authorized E01 preparation; preserved plan revision 2 and opened revision 3. | User said “Do it. Let's start the first experiment,” then requested a positional-encoding discussion before training. Environment setup may proceed; no encoding selected, reconstruction model trained, or cloud spending initiated. |

| 2026-11-30 | Recorded fresh initialization for each context length (D26); removed table resizing from the encoding rationale. Selected learned joint/time tables for the authorized E01 pilot and froze a concrete plan/configuration. | User clarified that each context uses a new model and instructed “then just start the first experiment.” Pilot settings are not claims of optimality or commitments for later experiments. |

| 2026-11-30 | Completed E01: pinned frozen frontend, independent full-attention model, local benchmark, 500-update learning check, W&B artifacts, checkpoint verification, and local animation. Recorded F01 and plan outcome revision 6 while preserving executed revision 5. | Training-clip coordinate RMSE 587.4→93.0 mm; 20.6 s training/evaluation; $0 cloud spend. The fit remains rough; no generalization or architecture-ranking claim. No follow-up run launched. |

| 2026-11-30 | Authorized E01's controlled 5,000-update follow-up and W&B comparison; preserved the 500-update run and plan revision 6, opened revision 7. | Change the optimization budget and evaluation checkpoints only. Same architecture/data/initialization/sampling/learning rate. Benchmark locally, audit agreement at update 500, report the final update, and review before any further run. |

| 2026-11-30 | Completed the authorized 5,000-update comparison and recorded F02; preserved executed plan revision 7 and added outcome revision 8. | Same update-500 weights/predictions, final RMSE 26.69 mm, 191.2 s locally. Reported final checkpoint despite a lower 3,000-update score. W&B report created; logging-only recovery tracked separately. No follow-up training launched. |

| 2026-11-30 | Recorded D27: broader-dataset training is the next agreed direction. Rechecked the paper, release preprocessing, cached partition inventory, and ambiguous source identifiers. | User asked whether the split had been decided after clarifying that E01 used one clip. It has not. P06/P12 retain proposed split and run details; no broader model training or test evaluation started. |

| 2026-11-30 | Recorded D28 accepting the supplied 60/20/20 split policy. Added the aggregate movement-balance inventory and sampling/evaluation proposals. | User accepted 60/20/20 and asked about imbalance. Ratio selection is settled; source verification, movement-family semantics, sampling weights, and the run budget remain open. No broader training started. |

| 2026-11-30 | Clarified the proposal for approximate 60/20/20 assignment of whole recording groups and random sampling of contiguous windows within training. | User raised preservation of temporal structure. Whole performances and camera views stay together; random example order/start positions do not imply random frame order or sharing one recording across partitions. No new split or implementation adopted. |

| 2026-11-30 | Authorized E10 (D29), inspected the complete release metadata, and benchmarked the unchanged frozen frontend at batch sizes 1/4/8. Compared current cloud rates and free-credit terms. | Best sampled Mac throughput 3.44 frames/s; approximately 103 hours for the full release before decoding/downloads/training. User asked for the cheapest cloud option. Modal credits may yield zero initial cost; Vast has substantially lower paid rates among checked candidates. No GPU rental or full-set training started. |

| 2026-11-30 | Clarified one-time frozen-2D cache creation versus recurring 3D experiment costs; added monthly Modal allowance conversions and labeled throughput scenarios. | User asked whether alternative attention would lower local cost and emphasized multiple future experiments. The 103-hour frontend estimate is independent of the 3D attention choice. Cached detections are reusable across the planned 3D variants; full-set training and alternative-attention timing remain unmeasured. |

| 2026-11-30 | Profiled the frozen frontend stages to explain the local extraction projection. | On 32 timed skating frames at batch 8, RT-DETR accounts for approximately 80% of synchronized elapsed time, ViTPose 10%, and processing/transfers 10%. The original 103-hour estimate covers the entire frontend. See [profile evidence](experiments/E10/results/mac_frontend_profile.json); no frontend change or cloud run was started. |

| 2026-11-30 | Connected the user's new Modal account and initiated a bounded L4 frontend benchmark; preserved E10 plan revision 1 and opened revision 2. | User authorized proceeding after account creation and expressed interest in a later separate experiment. Measure current extraction cost first; select the next experiment only after reviewing the baseline. No new architecture or second experiment selected. |

| 2026-11-30 | Completed L4 profiling, identical-input concurrent preprocessing checks, and a three-clip/759-frame extraction pilot; opened E10 plan revision 3. | Pure inference 18.5–21 FPS with four CPU preprocessing workers; full-clip processing additionally incurs decoding/download time. Labels and cache hashes verified locally; CUDA/MPS limb-assignment differences documented. No augmentation enabled and no later experiment selected. Full extraction remains within the authorized scope. |

| 2026-11-30 | Started the first bounded full-release extraction tranche with four L4 workers and W&B progress; adopted equal-recording-group training sampling as D30. | User selected “Equal recording groups.” Freeze the sampling implementation with reconstruction training after coverage/split checks. Confirmed that deterministic image preprocessing is enabled and random image/pose augmentation is absent. |

| 2026-12-01 | Verified a credential-free cloud continuation smoke check and resumed extraction with four deployed workers after the initial app stopped early; preserved executed plan revision 4 and opened E10 revision 5. Implemented the agreed sampler, cache validation, metadata screening, and Mac pilot training benchmark while waiting. | User requested automatic continuation and preparation in parallel. Existing caches are reused; two further four-hour stages bound continuation. W&B credentials remain on the Mac after automatic review rejected transferring them. Source-name ambiguities and full-data training/evaluation decisions remain open; no reconstruction training or new architecture experiment started. |

| 2026-12-01 | Recorded the bounded overnight extraction outcome: 5,146 clips/1,275,478 frames verified, eight failures retained for review, no active workers. | Seven missing person detections and one HTTP 503 download failure; no cache integrity errors. Reported credits used $29.96 and billed cost $0. No additional extraction, filtering, frontend change, or reconstruction training launched during the status check. |

| 2026-12-01 | Downloaded and verified all eight affected source clips; inspected seven first-failure frames and their neighbors. Preserved E10 revision 6 and opened revision 7. | User authorized download retry and visual review. Athletes remain visible in the inspected frames, mostly in low/falling poses. The bounded CUDA retry timed out; pose-cache coverage is unchanged. Modal reports $30 credits used/$0.04 billed. No missing-detection policy or new training run adopted. |

| 2026-12-01 | Completed the proposed local retry in 7.5 minutes: 1,743 frames scanned, the download-failed clip recovered as a separate 250-frame MPS candidate, and all seven other failures reproduced. Preserved E10 revision 8 and opened outcome revision 9. | Found 24 missed frames in nine gaps, maximum 8 frames. Several top low-score boxes target background/objects. Short-gap crop interpolation is a proposal for discussion, not adopted. CUDA cache, detector threshold, split, and model architecture remain unchanged; no additional cloud compute or training. |

| 2026-12-01 | Authorized a local crop-box interpolation review trial within E10; preserved plan revision 9 and opened revision 10. | User requested recovering and showing poses before adding them to training data. Fill only the nine existing bracketed gaps, preserve observed boxes, run frozen ViTPose on real images, and keep all results separate pending review. This is not adoption of a general fallback or a training-data merge. |

| 2026-12-01 | Completed the authorized crop-box interpolation trial in 68.5 seconds; preserved E10 revision 10 and opened outcome revision 11. Created overlays for every repaired frame and seven slow-motion review clips. | All 24 gap frames produced finite 2D predictions; all 1,469 observed boxes and the training manifest are unchanged. Visual inspection found side-assignment/limb-placement concerns, including some errors also present in neighboring observed-box frames. Results remain review-only; no training-data merge, general fallback adoption, or cloud compute. |

| 2026-12-01 | Preserved E10 revision 11 and opened revision 12 for hyperparameter discussion before training. | User judged interpolation successful, then requested stopping to discuss hyperparameters and batches/epochs. The 100,000-update schedule remains unapproved; no cache merge or E10 training occurred. |

| 2026-12-01 | Reopened E10 replacement sampling; preserved plan revision 12 and opened revision 13. | User questioned why an independent-window transformer would require replacement. Corrected the distinction between the agreed equal-group goal and the assistant's replacement implementation. Shuffled full-coverage epochs with weighting and equal-quota epochs are proposals; no training implementation changed. |

| 2026-12-01 | Adopted D32–D34; prepared the complete local cache, full-epoch trainer and checkpoint recovery; passed 19 tests and the batch-32 full-working-set benchmark. Preserved E10 revision 13 and opened execution revision 14. | User accepted the recovery inputs, batch 32, five-epoch warmup/cosine recipe, then explicitly selected unweighted MSE. No later action/weighting/context experiment is selected. Estimated full run 7.1 hours before contingency. |

## Next discussion

Review the full-data baseline before selecting another experiment. Batch size, full-data epochs, unweighted MSE, learning-rate schedule and checkpoint selection are now agreed in D33–D34. Per-movement errors will inform whether weighting deserves a separate comparison. A leave-action-out test is an early generalization proposal, not yet selected; control action/athlete/camera/frame-rate confounds and avoid tuning on its unseen-action test data. The 27-versus-81 context experiment still uses fresh models at each length.

### P12 — Broader-data baseline (selected as E10; run 1 active)

All 5,154 clips are available in a versioned local cache, including eight explicitly identified Mac recovery clips. The unchanged 27-frame architecture will train for five complete epochs at batch 32 using unweighted MSE. Full validation selects the checkpoint, and test follows selection. Report aggregate, per-joint and per-movement metrics. Use the supplied split with documented source-identity limitations; do not claim unseen-athlete/action generalization. E01's 26.69 mm one-clip fitting result is not a comparable held-out baseline. Exact configuration and provenance are in the E10 plan and W&B input Artifact.

### P13 — Concurrent Mac and Modal 2D extraction (historical proposal; bulk extraction complete)

The user proposed contributing Mac inference alongside the four active L4 workers. Early full-pipeline cloud progress totals approximately 51 FPS across four workers; the earlier Mac benchmark measured 3.44 FPS excluding downloads and decoding. Adding that Mac rate would ideally reduce remaining wall time by about 6% (roughly 25 minutes at the observed early throughput), before coordination overhead or any further local optimization. This is a projection, not a hybrid-run result.

A hybrid assignment should reserve complete camera-view clips, preserve their temporal order and existing dataset partitions, prevent duplicate work, and record each cache's device/backend and source/model versions. Balance assignments across movements and partitions so the backend does not become a split-specific cue. The existing CUDA/MPS comparison found occasional substantial limb-assignment differences despite the same frozen weights; identical serial/concurrent CPU preprocessing does not imply identical predictions across backends. The current workers already have fixed clip assignments, so adding a Mac worker requires explicit coordination. No mixed-backend cache or local extraction worker has been adopted or started. The working recommendation is to keep this baseline's extraction on CUDA for consistency, given the modest projected gain.


### P14 — Held-out-action generalization (discussion proposal only)

Question: does the reconstructor transfer to a movement absent from its 3D training data? This differs from comparing weighting policies on familiar actions. A potential first design withholds one action family from training and model-selection validation, groups all views/windows of each performance, and compares the full-data and action-excluded models on the same held-out test recordings. Training data volume/exposure also changes and must be reported or controlled before attributing differences specifically to action identity. Avoid mixed-action leakage and athlete/camera/frame-rate confounds. Action choice, seed repeats, uncertainty over recording groups and exact compute controls remain open. Frozen 2D pretraining may have included the action; the claim concerns unseen action in 3D reconstruction training. No such run has been authorized or scheduled.


Launch update, 2026-12-01: E10 run `ba9b8d61` started locally after the W&B startup fix and 100-update timing check. First training update is finite; no held-out result is available yet. Input Artifact: `nathanteverett/3d-reconstruction/e10-full-data-run-inputs:v0`. The executed plan is preserved as revision 14; live plan revision 15 records the launch.
