# Paper Dossier — Compact Monocular 3D Athletic Motion Reconstruction

**Last updated:** 2026-12-09 (All runs complete; zero Modal GPU containers running)  
**Author:** Nathan Everett  
**Repository:** `https://github.com/nathanteverett/3d-reconstruction` (currently private)  
**Target:** arXiv pre-print (`cs.CV`) / TechRxiv / Zenodo (and optional JOSS submission for *Motion Study*)

This document consolidates every verified metric, architecture spec, compute measurement, data-contract finding, artifact hash, citation, and limitation needed to draft the manuscript from one place. Every number below is taken directly from saved experiment artifacts.

---

## 1. Core Positioning & Manuscript Scope

**Honest framing (framework + empirical engineering study, not a SOTA leaderboard claim):**
1. **Compact local athletic 3D framework:** An independently implemented **0.807M-parameter** bidirectional alternating spatiotemporal transformer (`S→T→S→T`, 4 blocks, width 128, 4 heads) trained directly on frozen off-the-shelf 2D pose detections (RT-DETR + ViTPose-B) to predict hip-relative metric camera-frame 3D poses, packaged into a local macOS viewer (*Motion Study*) with an MCP agent interface.
2. **Controlled empirical design progression (E01–E12):**
   - Data-contract findings on AthletePose3D (missing facial labels, 35–67 mm head-proxy discrepancy, 90° camera rotation, and the `datareader_ap3d.py` resolution bug).
   - **Negative result (E03):** Classical 2D pre-filtering (Kalman filter, outlier gate, or both) degrades 3D position and velocity accuracy across all 18 athletic movements.
   - **Derivative supervision (E05–E06):** Supervised native-time velocity MSE plus a predicted acceleration-magnitude penalty slashes severe velocity-error tails (P99 `-37%` from E02 to E11) and spike rates without flattening true peak athletic speeds.
   - **Factorized attention & context (E07–E08):** Replacing 4 full-attention blocks with 4 alternating `S→T→S→T` blocks at identical parameter count cuts runtime 18% and improves accuracy; expanding context 27→87 frames yields further gains (`-4.67%` coordinate RMSE on matched test).
   - **Augmentation interaction (E04, E11, E12):** Removing synthetic image-occlusion substitutions slightly improves clean validation at 87 frames (E11 vs. E08: `47.09` vs. `47.60 mm`) but worsens MPJPE, velocity P99, and spikes at 27 frames (E12 vs. E07)—showing augmentation effects are context-dependent.
3. **2×2 Published-Baseline Positioning (Part 1 + Part 2):**
   - **On real noisy ViTPose-B 13-joint detections (same data, both trained from scratch):** Our 0.81M **E11** (`47.09 mm` coord RMSE at Ep 5) beats **MotionAGFormer-XS** (`2.24M` params, 12 dual-branch layers) on coordinate RMSE at Epochs 3–5 (`47.55 / 47.12 / 47.40 mm`) and sits within `0.29 mm` of its best Epoch 1 RMSE (`46.80 mm`) and ~1.6–2.9 mm of its Epoch 5 MPJPE/PA-MPJPE (`54.40 mm` 13J MPJPE; `43.17 / 25.90 mm` 12J macro MPJPE/PA), while training **7.5× faster per step** (`0.0605` vs. `0.4552 s/step` on Modal L4), using **7.1× less peak VRAM** (`1.26` vs. `8.94 GiB`), **6.2× less total wall-clock/cost** (`1.73 h / $1.83` vs. `10.64 h / ~$11.87`), and **2.8× fewer parameters**.
   - **On official 17-joint AthletePose3D GT 2D (81 frames):** Trained from scratch without Human3.6M pretraining or flip augmentation, 0.81M **E11-17J** reaches `20.42 mm` macro MPJPE / `16.87 mm` PA-MPJPE (vs. `12.57 / 9.69 mm` for 35.0M H36M-pretrained TCPFormer and `13.47 / 10.54 mm` for 4.82M H36M-pretrained MotionAGFormer-S), highlighting the capacity/pretraining gap on clean GT 2D—particularly on high-spin figure skating (`28.40 mm`), while outperforming both released checkpoints on running (`15.03` vs. `20.12–21.09 mm`).

---

## 2. Pipeline, Data Contract & Architecture Specs

### 2.1 End-to-End Inference Pipeline (Motion Study)
`RGB video (MP4/MOV/M4V)` → frozen `PekingU/rtdetr_r50vd_coco_o365` person detection (threshold `0.3`, largest-first then max-IoU box tracking) → frozen `usyd-community/vitpose-base-simple` (rev `a93ac0c67e0b7e2c55287d21d4c460c8f3c54d45`) 2D keypoints + confidence → 13-joint compression + aspect-preserving normalization (`xy = 2 * pixel_xy / W - [1, H/W]`, confidence unchanged) → sliding 87-frame windows (`[B, 87, 13, 3]`) → **E11** 3D lifter → uniform overlap average across all complete windows → root-relative camera-frame 3D positions in metres (hip midpoint = origin).

### 2.2 AthletePose3D Data-Audit Findings (A01)
From inspecting five raw AthletePose3D clips (1,119 frame-views across skating, running, discus) and the official release code:
- **Missing facial slots:** Four eye/ear slots in exported COCO projections are `NaN`, whereas raw `L_Tragion` / `R_Tragion` ear-region 3D markers are finite across sampled frames. Compressing the face to an equal-weight ear-midpoint `head` (input confidence = `min(left_ear_score, right_ear_score)`) yields **13 consistent joints** (`head`, L/R `shoulder`, `elbow`, `wrist`, `hip`, `knee`, `ankle`).
- **Head-proxy discrepancy:** The supplied head proxy and ear midpoint differ by medians of **35–67 mm** across clips, so the two definitions cannot be mixed.
- **Camera rotation & schema variance:** One running camera view requires applying the recorded 90° CCW rotation metadata; raw marker counts and ordering vary across files and must be mapped by name.
- **Official `datareader_ap3d.py` bug:** `DataReaderH36M.read_hw()` reads `dt_dataset['train']['video_w'][idx]` instead of `dt_dataset['test']['video_w'][idx]`, inflating unaligned MPJPE on released checkpoints from `12.57 mm` to `106.38 mm` (TCPFormer) and `13.47 mm` to `110.59 mm` (MotionAGFormer-S) while leaving scale-invariant PA-MPJPE unchanged (`9.69` and `10.54 mm`).
- **Dataset imbalance & split structure:** 2,856 train / 1,154 valid / 1,144 test clips across 18 raw action categories (3 sports: running at 120 FPS / 4 cameras, track-and-field at 60 FPS / 8 cameras / 1 athlete, figure skating at 60 FPS / 12 cameras). All 18 categories appear in all three supplied splits; the supplied split does not separate athletes.

### 2.3 Model Architecture & Loss (E11 Release Model)
- **Architecture (`src/reconstruction/alternating.py`):**
  - Linear input projection `3 → 128`, learned joint embedding (`13 × 128`), learned time embedding (`87 × 128`).
  - Four pre-LayerNorm residual transformer blocks in alternating `S → T → S → T` order (`width=128`, `heads=4`, FFN expansion `4` → hidden `512`, `GELU`, `dropout=0.0`, bidirectional attention with no causal mask).
  - Final LayerNorm + shared linear coordinate readout `128 → 3`.
  - **Parameter count:** `807,043` (13J / 87f); `806,787` (17J / 81f); `799,363` (13J / 27f).
- **Training objective:**
  $$\mathcal{L} = \mathcal{L}_{\text{pos}} + w_v \mathcal{L}_{\text{vel}} + w_a \mathcal{L}_{\text{acc}}$$
  - $\mathcal{L}_{\text{pos}}$: masked coordinate MSE in metres² over valid joints.
  - $\mathcal{L}_{\text{vel}}$: masked adjacent-frame native-time velocity MSE in $(\text{m/s})^2$, $w_v = 9.7507 \times 10^{-4}\ \text{s}^2$ (calibrated on training data to 10% position gradient ratio).
  - $\mathcal{L}_{\text{acc}}$: squared predicted second-difference magnitude in $(\text{m/s}^2)^2$ over valid triples, $w_a = 1.4435 \times 10^{-7}\ \text{s}^4$ (capped at 25% fresh-model gradient ratio).
- **Optimization:** 5 complete shuffled epochs without replacement (458,317 stride-1 windows/epoch, 71,615 updates at batch 32), AdamW (`lr=1e-3`, `weight_decay=0.01`, 1,000-step linear warmup + cosine decay to `1e-5`, grad clip `1.0`), FP32 (`TF32` disabled), seed `42`.

---

## 3. Complete Ablation Progression (E01–E12)

### 3.1 Validation Progression on Supplied AthletePose3D Split (Original ViTPose-B Detections)
All metrics computed in camera-frame, hip-relative coordinates after uniform overlap averaging over complete windows (no Procrustes or scale alignment). E02–E07 & E12 cover 1,154 validation clips (293,753 frames); E08, E09, E11 exclude 2 clips shorter than 87 frames, covering **1,152 clips (293,584 frames)**.

| Exp | Change from prior control | Ctx | Params | Hardware | Val Pos RMSE | Val 13J MPJPE | Val Vel RMSE | Val Vel P99 | Spikes / j-min | Runtime |
| --- | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| E01 | Single-clip pipeline check (500→5,000 steps) | 27 | 799,363 | M1 MPS | n/a | n/a | n/a | n/a | n/a | 3.2 m |
| E02 | Full-data baseline, 4 full-attn blocks, pos MSE | 27 | 799,363 | M1 MPS | 50.12 mm | — | 731.7 mm/s | 3,200.7 mm/s | — | 6.81 h |
| E03 | 2D Kalman / gate / both on frozen E02 inputs | 27 | 799,363 | M1 MPS | 51.75–53.20 mm | — | 749.2–792.8 | 3,356.3–3,437.8 | — | 0.60 h |
| E04 | + Synthetic image-occlusion aug (frozen 2D rerun) | 27 | 799,363 | M1 MPS | 51.50 mm | — | 732.3 mm/s | 3,191.6 mm/s | — | — |
| E05 | + Supervised adjacent-frame velocity MSE | 27 | 799,363 | M1 MPS | 50.97 mm | — | 667.2 mm/s | 2,385.9 mm/s | 31.33 | ~8.0 h |
| E06 | + Predicted acceleration-magnitude penalty | 27 | 799,363 | M1 MPS | 49.86 mm | — | 657.3 mm/s | 2,281.0 mm/s | 22.96 | 7.87 h |
| E07 | 4 full-attn → 4 alternating `S→T→S→T` blocks | 27 | 799,363 | M1 MPS | 48.39 mm | 56.36 mm | 646.2 mm/s | 2,073.0 mm/s | 21.12 | 6.45 h |
| E08 | Expand context 27 → 87 frames (with E04 aug) | 87 | 807,043 | M1 MPS | 47.60 mm | 56.63 mm | 642.2 mm/s | 2,006.6 mm/s | 19.78 | 20.39 h |
| E09 | Continue E08 for 5 more epochs (restarted cosine) | 87 | 807,043 | M1 MPS | 47.70 mm | — | 642.4 mm/s | 2,014.2 mm/s | — | 21.20 h |
| **E11** | **E08 without synthetic occlusion aug (app default)** | **87** | **807,043** | **Modal L4** | **47.09 mm** | **56.00 mm** | **641.2 mm/s** | **1,997.3 mm/s** | **19.46** | **~1.73 h** |
| E12 | E07 without synthetic occlusion aug (ep 2 best) | 27 | 799,363 | Modal L4 | 48.13 mm | 58.23 mm | — | 2,158.6 mm/s | 25.98 | ~0.81 h |

*Additional E11 vs. E08 validation 12-body-joint metrics (1,152 clips):*
- **E08 (val):** 12J pooled MPJPE `56.95 mm` / PA-MPJPE `32.71 mm`; 12J action-macro MPJPE `46.07 mm` / PA-MPJPE `28.85 mm`.
- **E11 (val):** 12J pooled MPJPE `56.15 mm` / PA-MPJPE `32.71 mm`; 12J action-macro MPJPE `45.60 mm` / PA-MPJPE `28.85 mm`; fast-motion signed speed bias `-116.6 mm/s`; median local peak speed ratio `1.020`; peak abs timing diff `0.0246 s`; jerk-error P99 `8.92M mm/s³`.

### 3.2 Matched Frozen Test-Set Evaluation (E07 vs. E08 — 1,142 Clips / 279,578 Frames)
Both checkpoints selected on validation before testing (two short clips of 84 & 86 frames excluded for common coverage). *Note: E11 has not yet been evaluated on test.*

| Matched Test Metric | E07 (27f, 0.80M) | E08 (87f, 0.81M) | Delta |
| --- | ---: | ---: | ---: |
| Position coordinate RMSE | 50.87 mm | **48.49 mm** | -4.67% |
| Mean joint position error (13J MPJPE) | 53.98 mm | **51.69 mm** | -4.25% |
| Position-error SD / P95 / P99 | 69.63 / 153.66 / 324.82 mm | **66.21 / 144.04 / 300.34 mm** | -7.5% P99 |
| Velocity coordinate RMSE | 680.90 mm/s | **674.27 mm/s** | -0.97% |
| Mean joint velocity error | 463.17 mm/s | **442.30 mm/s** | -4.51% |
| Velocity-error P95 / P99 | 1,331.35 / 2,475.13 mm/s | **1,266.72 / 2,380.32 mm/s** | -3.83% P99 |
| Velocity-error spikes / joint-minute | 34.15 | **30.70** | -10.1% |
| High-input-jump mean pos error | 100.75 mm | **91.58 mm** | -9.10% |
| Fast-motion signed speed bias (target 0) | -454.08 mm/s | **-437.49 mm/s** | better |
| Local peak speed ratio (target 1) | 0.9665 | 0.9649 | ~same |
| Local peak abs timing diff | 0.0261 s | 0.0263 s | ~same |
| 12-body-joint pooled MPJPE / PA-MPJPE (E08) | — | **52.40 / 39.41 mm** | — |
| 12-body-joint action-macro MPJPE / PA-MPJPE (E08) | — | **43.39 / 33.29 mm** | — |

### 3.3 E03 Classical 2D Filtering Negative Result (Full Validation, 1,154 Clips)
All three variants degraded every aggregate metric and worsened position RMSE in **all 18 movement categories**:
- **Kalman:** pos RMSE `+3.26%` (`50.12 → 51.75 mm`), vel RMSE `+2.39%`, vel P99 `+7.41%`.
- **Outlier Gate:** pos RMSE `+4.40%` (`50.12 → 52.33 mm`), vel RMSE `+7.99%`, vel P99 `+4.86%`.
- **Both:** pos RMSE `+6.14%` (`50.12 → 53.20 mm`), vel RMSE `+8.35%`, vel P99 `+6.10%`. Share of frames above original P99 rose from `1.00%` to `1.16%`.

### 3.4 Per-Action Spread on Matched Test (E08, 18 Categories)
From [experiments/E07/test_evaluation/results/per_action.csv](../experiments/E07/test_evaluation/results/per_action.csv):
- **Lowest error (track & field throws, 1 athlete):** Discus `16.58 mm`, Shot put `19.51 mm`, Glide shot put `19.51 mm`, Javelin `19.71 mm`, Spin discus `24.21 mm`.
- **Mid range:** Running `39.93 mm`, Flip `42.61 mm`, Lutz `44.23 mm`.
- **Highest error (high-spin skating jumps):** Axel `53.24 mm`, Salchow `53.41 mm`, Toeloop `60.84 mm`, Comb `64.46 mm`, Loop `80.30 mm`.

---

## 4. Complete 2×2 Published-Baseline Comparison

### 4.1 Part 1 — Official 17-Joint AthletePose3D Benchmark (81 Frames, GT 2D Inputs, Fixed `test['video_w']`)
Evaluated on all 3,067 validation clips (293,753 frames) from official `pose_3d.zip` (`pose_3d_v3`).

| Model | Params | Pretrained / Flip | Macro MPJPE | Macro PA-MPJPE | Pooled MPJPE / PA | Vel MPJVE | Vel P99 | `fs` / `rm` / `tnf` MPJPE (mm) |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | --- |
| **TCPFormer** (released, flip) | 35,000,755 | H36M + flip | 12.57 mm | 9.69 mm | 10.28 / 7.50 mm | 82.5 mm/s | 555.3 mm/s | 10.11 / 20.12 / 7.47 |
| **TCPFormer** (released, no-flip) | 35,000,755 | H36M + flip | 12.81 mm | 9.85 mm | 10.59 / 7.75 mm | 84.4 mm/s | 562.3 mm/s | 10.51 / 20.27 / 7.66 |
| **MotionAGFormer-S** (released, flip) | 4,817,119 | H36M + flip | 13.47 mm | 10.54 mm | 11.16 / 8.38 mm | 85.5 mm/s | 591.9 mm/s | 11.01 / 21.09 / 8.31 |
| **MotionAGFormer-S** (released, no-flip) | 4,817,119 | H36M + flip | 14.04 mm | 10.91 mm | 11.82 / 8.68 mm | 87.8 mm/s | 605.8 mm/s | 11.78 / 21.57 / 8.78 |
| **Our E11-17J** (Ep 90, no-flip) | **806,787** | Scratch, no flip | **20.42 mm** | **16.87 mm** | 23.91 / 19.95 mm | 201.9 mm/s | 1,283.5 mm/s | 28.40 / **15.03** / 17.83 |

*Notes on Part 1:*
- Under the unmodified official `datareader_ap3d.py` (`train['video_w']` bug), TCPFormer reports `106.38 mm` macro MPJPE (`9.69 mm` PA) and MotionAGFormer-S reports `110.59 mm` (`10.54 mm` PA).
- E11-17J trained in **1h 12m (~$1.35)** on a single Modal L4 (90 epochs, 53,730 updates). Its velocity gradient weight contributed only ~0.35% of initial position gradient on smooth GT 2D (vs. ~10% on noisy ViTPose detections).
- E11-17J outperformed both released checkpoints on Running (`rm`: `15.03` vs. `20.12–21.09 mm`), while trailing on high-spin skating (`fs`: `28.40` vs. `10.11–11.01 mm`) where H36M pretraining + 6×–43× capacity + flip augmentation dominate.

### 4.2 Part 2 — Real Noisy ViTPose-B 13-Joint Cache (87 Frames, Both Trained From Scratch, Zero Augmentation)
Byte-for-byte identical data (`e11_original.tar`: 2,840 train clips / 458,317 windows, 1,152 validation clips / 293,584 frames, 5 epochs / 71,615 updates, batch 32, FP32, TF32 disabled, seed 42, same Modal L4 GPU).

| Model | Params | L4 s/step | Peak VRAM | L4 Time / Cost | Coord RMSE | 13J MPJPE (P99) | 12J Pool MPJPE / PA | 12J Macro MPJPE / PA | Vel RMSE / P99 | Spikes / j-min | Fast Speed Bias | Jerk P99 |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Our E11** (Ep 5, best) | **0.81M** | **0.0605 s** | **1.26 GiB** | **1.73 h / $1.83** | **47.09 mm** | 56.00 (268.0) | 56.15 / 32.71 | 45.60 / 28.85 | 641.2 / 1,997 | 19.46 | -116.6 mm/s | 8.92M |
| **MotionAGFormer-XS** (Ep 1, best RMSE) | 2.24M | 0.4552 s | 8.94 GiB | 10.64 h / ~$11.87 | **46.80 mm** | **53.17** (281.3) | **53.44** / 33.67 | 46.02 / 30.64 | 636.3 / 1,977 | 18.00 | -203.9 mm/s | 9.05M |
| **MotionAGFormer-XS** (Ep 2) | 2.24M | 0.4552 s | 8.94 GiB | 10.64 h / ~$11.87 | 46.96 mm | 54.87 (265.0) | 55.30 / 30.75 | 44.74 / 27.30 | 629.7 / 1,854 | 15.16 | -35.9 mm/s | 7.85M |
| **MotionAGFormer-XS** (Ep 3) | 2.24M | 0.4552 s | 8.94 GiB | 10.64 h / ~$11.87 | 47.55 mm | 55.04 (265.7) | 55.42 / 30.00 | 44.03 / 26.25 | 629.2 / 1,841 | 14.27 | -5.2 mm/s | 7.36M |
| **MotionAGFormer-XS** (Ep 4) | 2.24M | 0.4552 s | 8.94 GiB | 10.64 h / ~$11.87 | 47.12 mm | 54.04 (**263.8**) | 54.48 / **29.99** | **43.08** / 25.97 | **628.3 / 1,823** | **13.45** | -54.7 mm/s | 7.17M |
| **MotionAGFormer-XS** (Ep 5, final) | 2.24M | 0.4552 s | 8.94 GiB | 10.64 h / ~$11.87 | 47.40 mm | 54.40 (266.4) | 54.77 / 30.00 | 43.17 / **25.90** | 628.8 / 1,837 | 13.57 | -45.8 mm/s | **7.14M** |

*Note on TCPFormer on 13J ViTPose (paused E13 benchmark):* Official 35.0M TCPFormer (`87 × 13`, batch 32, FP32) OOMed on L4 (24 GiB) and required **53.95 GiB allocated / 58.48 GiB reserved** on H100 (`0.5065 s/step`, projected **14.20 h / $65.45** on H100; **32.08 h / $96.44** on A100 80 GB).

---

## 5. Compute & Runtime Breakdown (Local Mac + Cloud)

| Component / Model | Hardware | Throughput / Cost | Notes |
| --- | --- | --- | --- |
| Frozen 2D Frontend (RT-DETR + ViTPose-B) | Apple M1 (16 GB) | **3.24 frames/s** (`277.23 s` / 898f clip) | Dominates end-to-end local video inference |
| 3D Lifter Inference (E02 27f, 0.80M) | Apple M1 (16 GB) | **495 frames/s** (`1.82 s` / 898f clip; `4.54 ms`/window) | 152× faster than 2D frontend |
| 3D Lifter Test Eval (E08 87f, 181k windows) | Apple M1 (16 GB) | `22.4 min` (`1,341 s` / 279,578 frames) | Includes stride-1 overlap stitching + diagnostics |
| E11 Training (0.81M, 87f, 5 ep) | Modal L4 (24 GB) | `0.0605 s/step`, `1.26 GiB`, **1.73 h / $1.83** | 7.5× faster/step than MotionAGFormer-XS |
| MotionAGFormer-XS Training (2.24M, 87f, 5 ep) | Modal L4 (24 GB) | `0.4552 s/step`, `8.94 GiB`, **10.64 h / ~$11.87** | 2.8× params, 7.1× VRAM, 6.2× wall-clock/cost vs. E11 |
| TCPFormer Training (35.0M, 87f, 5 ep — E13 probe) | Modal H100 (80 GB) | `0.5065 s/step`, `53.95 GiB`, **14.20 h / $65.45** | OOM on L4; 35.8× cloud cost vs. E11 |

---

## 6. Key Artifacts & Provenance Index

- **Research narrative & tables:** [docs/RESEARCH.md](RESEARCH.md), [docs/MODEL.md](MODEL.md), [ROADMAP.md](../ROADMAP.md)
- **E11 (0.81M, no-aug, app default):**
  - Config & results: [experiments/E11/config.json](../experiments/E11/config.json), [experiments/E11/results/results.json](../experiments/E11/results/results.json), [experiments/E11/results/modal_benchmark.json](../experiments/E11/results/modal_benchmark.json)
  - Training checkpoint SHA-256: `7677b1ee73f0622560832aa0b5ad5e0ab48e3861bf3a02f717ad8a3afd0c39b9`
  - Compact inference SHA-256: `e3f41e16284f212d77b5e0de13384966128377bf36645d848ca83c89da9e429e`
- **E07/E08 matched test & 12-body-joint PA-MPJPE:**
  - [experiments/E07/test_evaluation/REPORT.md](../experiments/E07/test_evaluation/REPORT.md), [experiments/E07/test_evaluation/results/per_action.csv](../experiments/E07/test_evaluation/results/per_action.csv)
  - [experiments/E08/published_baseline/results/e08_body12.json](../experiments/E08/published_baseline/results/e08_body12.json)
- **E12 (27f no-aug ablation):** [experiments/E12/comparison/REPORT.md](../experiments/E12/comparison/REPORT.md)
- **E13 (paused TCPFormer 13J capacity/cost probe):** [experiments/E13/results/modal_benchmark_h100.json](../experiments/E13/results/modal_benchmark_h100.json), [experiments/E13/results/modal_cost_probe_a10080.json](../experiments/E13/results/modal_cost_probe_a10080.json)
- **2×2 Published Benchmark Results:**
  - Part 1 released baselines: [experiments/published_benchmark/results/released_ap3d_baselines.json](../experiments/published_benchmark/results/released_ap3d_baselines.json)
  - Part 1 E11-17J: [experiments/published_benchmark/results/e11_17j_ap3d_results.json](../experiments/published_benchmark/results/e11_17j_ap3d_results.json)
  - Part 2 MotionAGFormer-XS-13J: [experiments/published_benchmark/results/magformer_xs_13j_benchmark.json](../experiments/published_benchmark/results/magformer_xs_13j_benchmark.json), [experiments/published_benchmark/results/magformer_xs_13j/results.json](../experiments/published_benchmark/results/magformer_xs_13j/results.json), [experiments/published_benchmark/results/magformer_xs_13j/history.json](../experiments/published_benchmark/results/magformer_xs_13j/history.json)
- **Released baseline checkpoint SHA-256s:**
  - `TCPFormer_ap3d_81.pth.tr`: `39e06fe27c751731f928ce7f636b470e209150ed8c70ee49890625ac8aaf1925`
  - `motionagformer-s-ap3d.pth.tr`: `abae77098857c338a8a48a35abdb1c300556ff776d06ef217569f0ae030fd230`
  - `pose_3d.zip`: `504d20ea2dbddf02e2fd5736ec5f1c02502dd37bd271bc56bdf5e6f4929688a4`

---

## 7. Reference Bank (Verify Every Entry Before arXiv Submission)

> **arXiv 2026 reminder:** Verify every author name, title, venue, year, and arXiv/DOI ID against the source PDF before submitting (arXiv enforces a strict ban for citation errors).

1. **AthletePose3D (CVPRW CVSports 2025):** Yeung, C., Suzuki, T., Tanaka, R., Yin, Z., & Fujii, K. (2025). *AthletePose3D: A Benchmark Dataset for 3D Human Pose Estimation and Kinematic Validation in Athletic Movements*. arXiv:2503.07499 (v3).
2. **SportsPose (CVPRW CVSports 2023):** Ingwersen, C. K., et al. (2023). *SportsPose: A Dynamic 3D Sports Pose Dataset*. arXiv:2304.01865.
3. **PoseFormer (ICCV 2021):** Zheng, C., et al. (2021). *3D Human Pose Estimation With Spatial and Temporal Transformers*. arXiv:2103.10455.
4. **MixSTE (CVPR 2022):** Zhang, J., et al. (2022). *MixSTE: Seq2seq Mixed Spatio-Temporal Encoder for 3D Human Pose Estimation in Video*. arXiv:2203.00859.
5. **MotionBERT (ICCV 2023):** Zhu, W., et al. (2023). *MotionBERT: A Unified Perspective on Learning Human Motion Representations*. arXiv:2210.06551.
6. **MotionAGFormer (WACV 2024):** Mehraban, S., Adeli, V., & Taati, B. (2024). *MotionAGFormer: Enhancing 3D Human Pose Estimation With a Transformer-GCNFormer Network*. WACV 2024.
7. **TCPFormer (AAAI 2025):** *Learning Temporal Correlation with Implicit Pose Proxy for 3D Human Pose Estimation*. arXiv:2501.01770.
8. **SimpleBaseline 2D→3D (ICCV 2017):** Martinez, J., et al. (2017). *A Simple Yet Effective Baseline for 3D Human Pose Estimation*. arXiv:1705.03098.
9. **ViTPose (NeurIPS 2022):** Xu, Y., et al. (2022). *ViTPose: Simple Vision Transformer Baselines for Human Pose Estimation*.
10. **RT-DETR (CVPR 2024):** Zhao, Y., et al. (2024). *DETRs Beat YOLOs on Real-time Object Detection*.
11. **Corruption/Occlusion Robustness:** Hoang et al. (CVPRW 2024), *Improving the Robustness of 3D Human Pose Estimation: A Benchmark*; Lino et al. (arXiv:2504.10350).

---

## 8. Limitations, Licensing & arXiv Disclosure Checklist

- **Limitations to state explicitly:**
  - Single random seed (`42`) across training runs; no multi-seed variance intervals yet.
  - Supplied AthletePose3D 60/20/20 split shares athletes and actions across partitions (and contains only one track-and-field athlete); unseen-athlete and cross-dataset (e.g., SportsPose) generalization remain untested.
  - Earlier E02/E04 work evaluated on the supplied test partition; E11 has validation results only so far.
  - Outputs are hip-relative camera-frame 3D coordinates without global trajectory, floor contact, ground-reaction forces, or calibrated 3D uncertainty; not a clinical or injury-assessment tool.
  - Frozen 2D frontend (RT-DETR + ViTPose-B) dominates total local inference runtime; efficiency claims apply strictly to the 3D lifting stage.
  - Bidirectional 87-frame context is offline; live/causal streaming with a lightweight 2D estimator is future work.
- **Licensing & release checks before going public:**
  - Code is Apache-2.0 ([LICENSE](../LICENSE)); third-party notices in [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md).
  - AthletePose3D is restricted to **non-commercial scientific research** and prohibits redistributing dataset files without written permission; check weight/figure-frame redistribution rights before posting public checkpoints or video stills.
  - Verify `IMG_6066.MOV` and personal footage stay excluded from public Git history before making the repository public.
- **Draft AI-use disclosure (for arXiv Methods / Acknowledgments):**
  > *"AI coding and editing assistants were used during software implementation, experiment orchestration, and manuscript editing. All experimental protocols, model evaluations, quantitative claims, and bibliographic references were independently reviewed and verified by the author."*
