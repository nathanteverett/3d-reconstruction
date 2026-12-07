# E02 — Full-data baseline results

Completed 2026-12-02. [W&B run](https://forge.coreweave.com/wandb/nathanteverett/3d-reconstruction/runs/ba9b8d61), [exact results](results/full_data_run_1.json).

**Validation: 50.12 mm. Test: 51.65 mm.** Both are coordinate RMSE over unique frames after averaging overlapping predictions, not MPJPE. Epoch 5 was selected using validation alone; test was evaluated once afterward on 1,144 clips / 279,748 frames.

| Epoch | Validation RMSE |
|---|---:|
| 1 | 55.35 mm |
| 2 | 52.47 mm |
| 3 | 50.67 mm |
| 4 | 50.56 mm |
| 5 | **50.12 mm** |

Validation error fell 9.45% from epoch 1. Improvements became smaller after epoch 3. Test error varies substantially by movement: Loop 84.87 mm, Comb 70.30 mm, Running 41.54 mm, Discus 17.05 mm. These observations do not identify the cause of the differences or establish a need for weighting.

The unchanged 799,363-parameter full-attention model used 27 frames, 13 joints, batch 32, unweighted MSE and five complete epochs: 98,355 updates. Recorded active training-plus-validation time was 6.81 hours, excluding the final test and logging overhead. Sleep extended elapsed wall time; the original process resumed and completed. Reconstruction training used the Mac.

W&B reports the run finished and the selected checkpoint/results Artifact committed; both file digests match local copies. [Verification](results/run_1_completion_verification.json). The hourly watchdog switched to 10-minute checks near completion and stopped automatically.

**Limits:** one seed and the supplied release split; no unseen-athlete/action claim. E01 measured fitting one training clip and is not a comparable held-out baseline. Velocity accuracy and alternative attention/context configurations remain untested. Review these results before selecting the next experiment.

Local demos requested after completion: [skating jump](cache/demo_ba9b8d61/loop.mp4), [running](cache/demo_ba9b8d61/running.mp4), [discus](cache/demo_ba9b8d61/discus.mp4). Each shows cached 2D detections and predicted/reference 3D skeletons at half speed. The first lexicographic test clip per action was selected before inspecting its prediction; clip coordinate RMSE is 44.38, 26.97 and 18.03 mm respectively. These are qualitative replays with the fixed epoch-5 checkpoint, not a new aggregate test or experiment. Footage and per-frame outputs remain local; the completed run's original results are unchanged. [Demo provenance](cache/demo_ba9b8d61/demo_manifest.json).

Failure inspection of those saved predictions: the skating frame at 2.30 s has 100.83 mm frame coordinate RMSE, including a **496.4 mm right-wrist 3D distance error** relative to the released label. This intentionally selected failure illustrates how an average can conceal a large local error; it does not establish the cause. [Frame](cache/demo_ba9b8d61/highest_error_demo_frame.png), [measurements](cache/demo_ba9b8d61/failure_example.json). Use validation examples for further diagnostics guiding model changes.

The subsequent [confidence/error pilot](cache/demo_ba9b8d61/confidence_error_pilot.json) found inconsistent associations on the three demos: pooled joint-level rank correlation 0.034, with variation by joint and movement. This small correlated sample does not calibrate confidence as 3D accuracy. Raw ViTPose scores can exceed 1 and are not probabilities.

The frozen pipeline also processed all 898 frames of the user's native-30-FPS personal video locally. There are no reference 3D labels, so the [time plots](cache/personal_IMG_6066/diagnostics.png) show raw 2D scores and disagreement between overlapping 3D predictions, **not accuracy**. [Inference provenance and definitions](cache/personal_IMG_6066/summary.json). No model weights or aggregate benchmark results changed.

[Inference-only benchmark](results/mac_inference_benchmark.json): the cached 898-frame clip took **1.82 s** for 3D prediction plus overlap averaging (**495 source frames/s**), versus **277.23 s** for its 2D frontend (**3.24 frames/s**). Batch-1 latency for one complete 27-frame window was **4.54 ms median / 5.49 ms p95**. These warm processing measurements exclude loading/rendering and are not live camera latency; the current averaging policy requires 26 future frames as well. The 2D frontend is the current Mac inference bottleneck.
