# Research and model iteration

This document records the experimental progression that produced the current demo model (E11) for Motion Study. E01–E09 were trained locally from scratch on Apple silicon; E11/E12 were trained from scratch on Modal CUDA GPUs using the supplied [AthletePose3D](https://github.com/calvinyeungck/AthletePose3D) release split, with the 2D frontend kept frozen throughout.

## Problem setup and data findings

The pipeline runs frozen RT-DETR person detection followed by frozen ViTPose-B 2D pose estimation, then lifts sequences of 2D joint coordinates and detector confidence scores to root-relative camera-frame 3D positions.

Inspecting five AthletePose3D clips (1,119 frame-views across skating, running, and discus) before training surfaced three constraints that shaped the joint contract and preprocessing:

- Four eye and ear slots in the exported facial labels are `NaN`, while raw left and right ear-region markers are finite across sampled frames. Compressing the face to a single `head` point defined as the ear midpoint gave 13 consistent joints (`head`, plus left and right shoulders, elbows, wrists, hips, knees, and ankles).
- The supplied head proxy and ear midpoint differ by medians of 35 to 67 mm across clips, so the two definitions cannot be mixed.
- Camera rotation metadata (for example, a 90-degree rotation on one running view) and per-file marker ordering must be applied explicitly rather than assumed uniform.

Training used 2,856 video files (374 filename groups) from the supplied release split. The dataset is uneven across sports and camera rigs (running is recorded at 120 FPS with 4 cameras, track-and-field at 60 FPS with 8 cameras and one athlete, and skating at 60 FPS with 12 cameras). All experiments used the supplied train/validation/test partitions without resampling validation or test.

## Progression from E01 to E09

All held-out metrics below are computed in camera-frame, hip-relative coordinates after uniform overlap averaging over complete windows so each source frame is scored once. No Procrustes or scale alignment is applied.

| Experiment | Change from prior control | Context | Params | Val pos RMSE | Val vel RMSE | Val vel P99 | Runtime | Outcome |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| E01 | Single-clip pipeline check (500 -> 5,000 updates) | 27 | 799,363 | n/a | n/a | n/a | 3.2 min | Training-clip RMSE fell 92.99 -> 26.69 mm; verified pipeline and overlap scoring |
| E02 | Full-data baseline, 4 full-attention blocks, position MSE | 27 | 799,363 | 50.12 mm | 731.74 mm/s | 3,200.71 mm/s | 6.81 h | Baseline established; 51.65 mm on full 1,144-clip test |
| E03 | 2D Kalman filter, outlier gate, or both on frozen E02 inputs | 27 | 799,363 | 51.75 to 53.20 mm | 749.22 to 792.83 mm/s | 3,356.25 to 3,437.82 mm/s | 0.60 h | Negative result; every filter worsened RMSE and SD |
| E04 | Synthetic image-occlusion augmentation (rerun frozen 2D frontend) | 27 | 799,363 | 51.50 mm | 732.29 mm/s | 3,191.61 mm/s | n/a | Improved occluded velocity tails, worsened original-input position |
| E05 | Add supervised adjacent-frame velocity MSE | 27 | 799,363 | 50.97 mm | 667.19 mm/s | 2,385.87 mm/s | ~8.0 h | Large velocity tail reduction (-25.25% P99 vs E04) |
| E06 | Add predicted acceleration-magnitude penalty | 27 | 799,363 | 49.86 mm | 657.29 mm/s | 2,280.95 mm/s | 7.87 h | Beat E02 on position RMSE; cut velocity-error spikes by 26.71% vs E05 |
| E07 | Replace 4 full-attention blocks with S->T->S->T alternating blocks | 27 | 799,363 | 48.39 mm | 646.22 mm/s | 2,073.04 mm/s | 6.45 h | Better accuracy and 18.04% faster than E06 at identical parameter count |
| **E08** | Expand window from 27 to 87 frames (4 alternating blocks) | **87** | **807,043** | **47.60 mm** | **642.24 mm/s** | **2,006.59 mm/s** | **20.39 h** | **Previous release model; 48.49 mm on matched test vs E07 50.87 mm** |
| E09 | Continue E08 for 5 more epochs with restarted cosine cycle | 87 | 807,043 | 47.70 mm (best) | 642.41 mm/s | 2,014.21 mm/s | 21.20 h | Lower training error (-8.94%) but no validation gain; kept E08 epoch 5 |

E02 through E07 were evaluated on all 1,154 validation clips (293,753 frames). E08 and E09 exclude two validation clips shorter than 87 frames, covering 1,152 clips (293,584 frames); on that matched 1,152-clip subset, E07 scores 48.3867 mm position RMSE and 646.3075 mm/s velocity RMSE.

## What changed and what worked

### Baseline and inference bottleneck (E01, E02)

E01 trained a four-block, width-128 full-attention transformer on a single clip to verify training, checkpointing, and overlap-stitching logic. Extending optimization from 500 to 5,000 updates dropped training-clip coordinate RMSE from 92.99 mm to 26.69 mm in 191.2 seconds locally.

Scaling the same 799,363-parameter architecture to the full dataset for five epochs (98,355 updates, batch 32) in E02 reached 50.12 mm validation coordinate RMSE and 51.65 mm on the 1,144-clip test set. Error varied widely by movement: 17.05 mm on Discus and 41.54 mm on Running, compared with 70.30 mm on Comb and 84.87 mm on Loop.

Benchmarking inference on an 898-frame clip on Apple silicon showed that 3D lifting plus overlap averaging took 1.82 seconds (495 source frames/s; 4.54 ms median latency per 27-frame window), whereas the frozen 2D frontend took 277.23 seconds (3.24 frames/s). A small pilot checking raw ViTPose confidence scores against 3D errors found a pooled rank correlation of 0.034; detector scores can exceed 1 and do not act as calibrated 3D uncertainty.

### Classical 2D filtering failed at scale (E03)

Because isolated 2D detector jumps caused visible 3D glitches, E03 tested a Kalman filter, an outlier gate, and both combined on 2D inputs before passing them to the frozen E02 model. On full validation (1,154 clips), all three variants degraded every aggregate error metric:

- Kalman: position RMSE +3.26% (50.12 -> 51.75 mm), velocity RMSE +2.39%, velocity P99 +7.41%.
- Gate: position RMSE +4.40% (50.12 -> 52.33 mm), velocity RMSE +7.99%, velocity P99 +4.86%.
- Both: position RMSE +6.14% (50.12 -> 53.20 mm), velocity RMSE +8.35%, velocity P99 +6.10%.

Although the combined filter reduced mean error on the control's worst 1% of velocity frames by 20.5%, it created new errors elsewhere (the total share of frames above the original P99 threshold rose from 1.00% to 1.16%), and position RMSE worsened in all 18 movement categories. Input filtering was dropped. In the desktop app, the optional **Smooth overlay** toggle applies smoothing strictly to the rendered 2D drawing and leaves model inputs, 3D predictions, exports, and agent data untouched.

### Synthetic occlusion and temporal losses (E04, E05, E06)

Rather than filtering inputs at inference time, E04 placed synthetic occluding patches onto training images and reran the frozen 2D frontend so the 3D lifter trained on authentic detector failures while keeping ground-truth 3D targets unchanged. On geometrically covered validation joints, velocity P99 dropped from 6,593.70 to 5,726.96 mm/s and position RMSE edged down from 66.96 to 66.20 mm, while original-input validation position RMSE rose from 50.12 to 51.50 mm (original-input test RMSE was nearly unchanged: 51.60 vs 51.65 mm).

Keeping E04's augmentation and architecture fixed, E05 added supervised adjacent-frame velocity MSE. Original-input validation velocity RMSE fell 8.89% (732.29 -> 667.19 mm/s), velocity P99 fell 25.25% (3,191.61 -> 2,385.87 mm/s), and velocity RMSE on large 2D input jumps fell 42.94% (2,141.56 -> 1,222.01 mm/s). Position RMSE also recovered slightly to 50.97 mm, though fast-motion speed underestimation increased (-80.90 -> -144.25 mm/s).

E06 added a penalty on predicted acceleration magnitude. Selected at epoch 4, it improved both position RMSE (50.97 -> 49.86 mm, passing the E02 baseline) and temporal continuity: acceleration-error P99 dropped 21.82%, jerk-error P99 dropped 32.35%, and velocity-error spike frequency fell 26.71% (31.33 -> 22.96 events per joint-minute). Fast-motion signed speed bias deepened to -192.64 mm/s, so checking speed preservation remained important in later runs.

### Alternating attention unlocked longer context (E07, E08)

Full spatiotemporal attention scales quadratically with frames times joints; a prelaunch estimate for an 81-frame full-attention run was 37.33 hours locally. Before expanding context, E07 replaced the four full-attention blocks with four alternating spatial-then-temporal (`S->T->S->T`) blocks at the exact same 27-frame context, 799,363 parameters, data, and losses as E06.

Alternating attention improved both accuracy and speed:

- Position RMSE fell 2.95% (49.86 -> 48.39 mm) and velocity P99 fell 9.11% (2,280.95 -> 2,073.04 mm/s).
- Fast-motion speed underestimation eased from -192.64 to -131.77 mm/s.
- Total local runtime dropped 18.04% (7.87 -> 6.45 hours).

With alternating attention cheaper to scale, E08 expanded the window from 27 to 87 frames (adding 7,680 parameters in the learned time embedding table, for 807,043 total) and trained for five epochs (71,615 updates) in 20.39 hours locally. On the matched 1,152-clip validation set, E08 improved coordinate RMSE from 48.39 to 47.60 mm (-1.63%), position P99 from 283.75 to 266.24 mm (-6.17%), velocity P99 from 2,072.42 to 2,006.59 mm/s (-3.18%), and spike frequency by 6.23%. Mean joint position error (+0.48%) and jerk-error P99 (+3.13%) were slightly worse, and synthetic-occlusion results were mixed. Changing context length also changes window counts, frame exposure, and overlap averaging, so E08 is not a pure isolation of temporal receptive field alone.

### Continuation check and final selection (E09 and matched test)

E09 resumed E08 epoch 5 for five additional epochs using a restarted cosine learning-rate cycle (500-update ramp from 0.00001 to 0.0001, then decay back to 0.00001) while keeping architecture, data, augmentation, and losses fixed. Training position RMSE fell 8.94% (15.21 -> 13.85 mm by epoch 10), but validation position RMSE did not beat epoch 5 in any added epoch (best was epoch 9 at 47.70 mm vs epoch 5 at 47.60 mm). E08 epoch 5 was kept unchanged as the release model.

On the subsequent frozen-model evaluation across the 1,142 eligible test clips (279,578 frames; two clips of 84 and 86 frames excluded by the 87-frame rule), E08 outperformed E07 across position, velocity, and spike metrics:

- Position coordinate RMSE: 48.49 mm (E08) vs 50.87 mm (E07), a -4.67% difference.
- Mean joint position error: 51.69 mm vs 53.98 mm.
- Position P99: 300.34 mm vs 324.82 mm.
- Velocity coordinate RMSE: 674.27 mm/s vs 680.90 mm/s; velocity P99: 2,380.32 vs 2,475.13 mm/s.
- Velocity-error spikes: 30.70 vs 34.15 per joint-minute.

Full test metric tables and limitations are documented in [docs/MODEL.md](MODEL.md).

## No-augmentation follow-up (E11, E12)

E11 repeats the 87-frame recipe with synthetic occlusion substitutions disabled and original detections retained. Epoch 5 was selected: validation coordinate RMSE 47.0931 mm versus E08's 47.5990 mm, velocity RMSE 641.2083 versus 642.2379 mm/s, and velocity-error P99 1,997.2872 versus 2,006.5923 mm/s. The user selected E11 in a blinded comparison for the app. E11 has no test result yet.

E12 repeats the 27-frame E07 recipe without synthetic augmentation. Its selected epoch 2 improves coordinate RMSE slightly (48.1315 versus 48.3876 mm), but worsens mean joint error (58.2261 versus 56.3636 mm), velocity-error P99 (2,158.5906 versus 2,073.0415 mm/s) and spike rate (25.9821 versus 21.1190 per joint-minute). Thus removing augmentation was not uniformly beneficial.

E11/E08 share 1,152 validation clips; E12/E07 share 1,154. Both ablations also change hardware from MPS to CUDA and use one seed. E13 is a separate official-TCPFormer architecture comparison using E11's cached inputs and training recipe; it has not supplied a completed comparison or an app replacement.

## Scope and limitations

- Every training run used a single random seed on the supplied AthletePose3D release split; these comparisons do not establish statistical significance across seeds or generalization to unseen athletes and sports.
- Earlier E02 and E04 work also evaluated on the supplied test partition, so E08's test evaluation is its first test run, not an assertion that the test split was untouched across the entire project.
- Outputs are hip-relative camera-frame 3D coordinates without global trajectory, floor contact, forces, or calibrated uncertainty.
