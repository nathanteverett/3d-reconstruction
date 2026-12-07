# E10 — Full AthletePose3D baseline

Date: 2026-11-30  
Status: **Full-set experiment authorized; metadata inspection and Mac frontend benchmark complete. Modal authentication verified; bounded L4 benchmark initiated. No full-set reconstruction training has started.**  
Plan revision: 2 — Modal benchmark authorized; [previous revision](plan_revisions/01_preparation_compute_selection.md)

## Scope

The user requested “Do the experiment on the full set” after accepting approximately 60/20/20 partitions and discussing whole-recording grouping and contiguous temporal windows. Use all eligible AthletePose3D recordings in the supplied training/validation/test release, with explicit accounting for any invalid data; do not silently substitute another tiny subset. SportsPose remains a separate future dataset/evaluation question.

Keep E01's frozen RT-DETR/ViTPose revisions, 13-point joint contract, root-relative camera-frame output, 27-frame context, four full-attention blocks, width 128, four heads, learned joint/time embeddings, and coordinate MSE. A new reconstructor is initialized independently. No attention, context, velocity-loss, or capacity ablation is bundled into this experiment.

## Preparation evidence

All 5,154 metadata files were downloaded with bounded byte ranges and verified against ZIP member lengths and CRCs. The [inventory](results/release_inventory.json) records:

| Supplied partition | Camera-view videos | Frames in metadata | Contiguous 27-frame windows |
| --- | ---: | ---: | ---: |
| Training | 2,856 | 703,720 | 629,464 |
| Validation | 1,154 | 293,753 | 263,749 |
| Test | 1,144 | 279,748 | 250,004 |

All metadata list the target landmark names needed for the 13-point contract. No clip is shorter than 27 frames according to metadata. There are 233 rotated camera-view clips. Decoded frame counts, coordinate validity, rotations, and detection continuity must still be verified during preparation.

No raw target file has the same size/CRC fingerprint in multiple partitions. This is an exact-file screening check, not proof that there are no overlapping performances or that athletes are disjoint. Preserve source identity and all synchronized views when verifying and freezing the split manifest. The supplied partition ratios are not expected to match exactly by camera-file count. Test metadata inspection is permitted; test prediction errors remain unused for model selection.

## Compute decision

The Mac benchmark used the same frozen image-only detector/crop/pose pipeline, float32, with batch sizes 1/4/8. Batch 8 measured 3.44 frames/second on the inspected skating view, approximately 103 hours for all 1,277,221 frames before video decoding, downloads, and reconstruction training. This exceeds the user's 8–12-hour local preference. It is a projection from one view, not a completed full-set timing.

Use a short CUDA benchmark to choose a cloud extraction instance by measured cost per frame, then cache detections and return them for local reconstruction training. [Current cloud price comparison](CLOUD_OPTIONS.md). The user created a Modal account and authorized proceeding; browser authentication was verified. A Modal client is installed in an isolated `.cache/cloud-tools` environment; E01's environment was not modified. The initial benchmark requests one L4, four CPU cores, and 16 GiB RAM, with a 600-second execution timeout, no retries, and one container maximum. It uses three private training clips (skating, rotated running, discus), pinned frozen weights and inference-library versions, float32, and eight measured batches at sizes 1/4/8/16. Setup/build costs are recorded separately from timed inference. A successful account connection does not establish the available credit balance or confirm that dashboard spend limits were configured.

Extraction is reusable across the planned 3D attention/context/loss experiments while the 2D frontend, cropping, and source frames are unchanged. The 103-hour estimate is this one-time frontend cost, not the cost of a reconstruction training run. An E01-throughput projection for one pass over all 629,464 training windows is 1.56 hours on the Mac before data/evaluation overhead; alternative attention runtime and the needed number of passes are not yet measured. Assess recurring compute usage separately from cache creation, including Modal's recurring monthly credit rather than treating it as a one-time promotion.

A separate [synchronized stage profile](results/mac_frontend_profile.json), batch 8 over 32 timed frames of the same skating view, attributes approximately 255 ms/frame (80%) to RT-DETR person detection, 33 ms (10%) to ViTPose inference, and 31 ms (10%) to preprocessing, transfers, and postprocessing. Its total is 319 ms/frame; additional synchronization and run variability make this distinct from the original 291 ms/frame throughput benchmark. The 103-hour projection describes the complete frontend, not ViTPose alone. Detector optimization is an investigation candidate; no detector, detection frequency, crop policy, or precision change has been adopted. This follow-up profile postdates the W&B preflight v0 artifacts and does not alter that archived snapshot.

`benchmark_frontend.py` now supports both MPS and CUDA and explicit video/output paths. CUDA execution has not been validated on hardware yet. `inspect_release.py` and `summarize_release.py` preserve source metadata locally; no dataset footage, coordinates, or raw metadata are uploaded to W&B or GitHub.

## Execution after compute access

1. Benchmark the unchanged frozen frontend on representative training views, including rotation handling; record GPU/runtime/cost and verify decoded outputs.
2. Extract and cache all eligible release detections, with resumable per-clip outputs and an explicit failure/coverage report. Ground-truth coordinates do not provide detector inputs or person boxes.
3. Verify grouping, mappings, valid targets, and decoded-frame agreement; freeze a full manifest. Sampling operates on contiguous windows; no independent frame split or shuffled frame order.
4. Benchmark the actual full-set training/evaluation workload on the Mac and freeze a run configuration, including the bounded update budget, sampling distribution, checkpoint selection, and evaluation coverage. These operational details are not replaced by the old one-clip 5,000-update budget.
5. Execute one full-set baseline, version it in W&B, report training and validation errors and per-movement coverage, and evaluate the chosen checkpoint on test only after selection. Compare scope and generalization with E01 without treating training-clip RMSE as a held-out baseline.

This preparation record does not claim the full experiment has run. Architectural changes still require discussion; the user has authorized progressing the full-set experiment and finding the cheapest suitable cloud compute.

The user also expressed interest in a separate experiment using remaining credits after reviewing this baseline. Preserve serial experimentation: no second experiment has been selected or launched. The planned context-window comparison remains an early candidate, with a freshly initialized model at each context length; choose its scope after reviewing E10 evidence and remaining compute allowance.
