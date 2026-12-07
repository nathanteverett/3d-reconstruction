# E10 — Full AthletePose3D baseline

Date: 2026-12-01  
Status: **The CUDA cache remains at 5,146/5,154 clips. Local retry recovered a separate 250-frame MPS candidate for the download-failed clip; all seven other first failures reproduced. Their full local scans contain 24 missed frames in nine gaps (maximum 8 frames). Recovery policy and cross-backend cache acceptance remain for discussion; no reconstruction training has started.**  
Plan revision: 9 — local retry outcome; [executed local scope](plan_revisions/08_local_retry_plan.md)

## Scope

The user requested “Do the experiment on the full set” after accepting approximately 60/20/20 partitions and discussing whole-recording grouping and contiguous temporal windows. Use all eligible AthletePose3D recordings in the supplied training/validation/test release, with explicit accounting for any invalid data; do not silently substitute another tiny subset. SportsPose remains a separate future dataset/evaluation question.

Keep E01's frozen RT-DETR/ViTPose revisions, 13-point joint contract, root-relative camera-frame output, 27-frame context, four full-attention blocks, width 128, four heads, learned joint/time embeddings, and coordinate MSE. A new reconstructor is initialized independently. No attention, context, velocity-loss, or capacity ablation is bundled into this experiment.

**Agreed training sampler (D30):** choose a verified training recording group uniformly, then a camera view uniformly, then a valid contiguous 27-frame window uniformly within that view. The user selected equal recording groups on 2026-11-30. This balances recording contribution, not movement classes; report per-movement errors. Augmentation remains disabled. Freeze the executable sampler and seed with the training run after coverage/split checks.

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

`benchmark_frontend.py` supports both MPS and CUDA and explicit video/output paths; CUDA execution and saved cache results have now been validated on L4. `inspect_release.py` and `summarize_release.py` preserve source metadata locally; no dataset footage, coordinates, or raw metadata are uploaded to W&B or GitHub.

## Execution after compute access

### Completed cloud checks

- The unchanged serial pipeline measured 9.58–12.13 FPS on three training views. [W&B benchmark and source artifact](https://forge.coreweave.com/wandb/nathanteverett/3d-reconstruction/runs/dbhud5u9).
- Concurrent calls to the same deterministic CPU image processors measured 18.54–20.96 FPS at batch 16 on L4. Each processor's warmup batch was checked for bitwise-identical model inputs at every tested batch size. Frozen weights, image transformations, confidence handling and float32 precision are unchanged. See [timings](results/modal_l4_parallel_preprocessing.json) and [local equivalence checks](results/preprocessing_equality_check.json). No random image or pose augmentation is enabled.
- Pure-inference projections are 16.9–19.1 GPU hours/$18.9–21.3, excluding downloads and decoding. Complete-clip timings are slower: the 759-frame pilot took 62.8 seconds including model initialization/downloads/decoding, with no failures. Per-clip steady timings extrapolate roughly $27–37 to the full release; this small sample is not a guaranteed bill and does not establish spare free credit for another run. Billing checked after the pilots showed approximately $0.13 credit applied and $0 billed, subject to reporting delay.
- All three downloaded cache hashes and 3D target arrays verified against local construction. Two geometry tests cover rotated camera axes and missing-root/target validity; four unrotated samples exactly match E01's target conversion. Rotated video coordinates use correspondingly rotated camera x/y axes to preserve x-right/y-down/z-forward. [Pilot verification](results/extraction_pilot_check.json).
- CUDA/MPS prediction differences remain despite the same frozen weights: most skating joint observations agree within a pixel, but a few limb assignments differ substantially. These were inspected and retained. The exact-input equivalence claim applies to concurrency on the same backend. Cache and backend versions must be fixed for subsequent 3D comparisons.
- L40S capacity was not obtained during the bounded attempt, which was cancelled; no L40S speed or cost advantage has been measured. Initial build/upload failures are preserved in the setup record. Direct cloud archive downloads are verified against local SHA256 hashes and ZIP CRCs.

### Full-cache execution bounds

Use the verified L4 pipeline, batch 16, with resumable per-clip files and up to four workers. Start with at most four hours per worker (approximately $17.85 of configured compute before startup); use observed whole-clip throughput and billing to decide continuation within the agreed approximately $100 project ceiling. The first tranche may not cover the entire release. Preserve successes, report every failure and unfinished clip, and do not silently omit them from training. Raw footage and labels stay in the private processing environment; W&B receives aggregate results and source/configuration versions.

**Automatic continuation authorized (D31):** the user requested automatic continuation after the cap so extraction can finish overnight. A one-off deployed Modal CPU coordinator waits until the original function has no running/queued inputs or containers on two checks, verifies cache identity/frame counts/hashes against the frozen 5,154-clip manifest, and launches only shards with unfinished clips. It uses the unchanged extraction source and contract. Up to two additional four-hour rounds are allowed, with at most four L4 workers and no unbounded retries. All successful caches are reused; integrity errors or unfinished/failed clips after that bound produce a review-needed status, never a false success. Per-stage reports are preserved before replacement. No reconstruction training or later experiment starts automatically.

The coordinator runs on Modal with a non-preemptible CPU allocation and durable status, so continuation does not require the Mac or this chat to stay open. It saves offline W&B records and source snapshots; the authenticated W&B sync stays on the Mac. Automatic approval review rejected the initial plan to transfer the local W&B credential to a Modal secret. That transfer was removed; no W&B credential is read or sent by the revised deployment. Cloud progress is retained even when the Mac sleeps, and W&B can catch up from saved records. Logs use a separate control volume so live W&B files do not prevent refreshing the extraction cache. Three continuation tests cover partial-file recovery, stable shard assignment, cumulative frame accounting, corruption handling, and the distinction between budget exhaustion and success.

The [cloud smoke check](https://forge.coreweave.com/wandb/nathanteverett/3d-reconstruction/runs/agabc0il) passed with all 3 clips/759 frames verified, no GPU calls, and successful local W&B synchronization. Full coordinator call `fc-01M8R0J0NXDXTEGDR2P9ZAQQ8Q` then launched four workers in the [deployed app](https://modal.com/apps/nathan-townsend-everett/main/deployed/3d-reconstruction-e10-overnight). Progress increased from 377 clips/88,424 frames to 383/89,791 at the first post-launch check, with no integrity errors. This verifies resumption, not completion. At most two additional four-hour rounds are configured; completion overnight remains a throughput estimate.

During setup, the original app was found stopped at 23:51:35 local time on November 30, after approximately 30 minutes, with no running workers. Its client reported a cancelled function call; the exact cancellation cause is unconfirmed. Its final reports contain 377 completed clips/88,424 frames and no clip failures. The stale local status was corrected to interrupted, and the [original W&B run](https://forge.coreweave.com/wandb/nathanteverett/3d-reconstruction/runs/2kyliu31) was marked failed. The account billing check at that point showed approximately $2.42 credits applied and $0 billed. Continuation now uses a deployed cloud job. The full extraction itself is not yet complete.

### Overnight outcome — 2026-12-01

Both bounded continuation rounds finished. The final cache audit verifies 5,146 clips / 1,275,478 frames, with zero integrity errors. Eight clips (1,743 frames) have no complete cache: seven stopped on a frame with no person detection, and one failed its archive download with HTTP 503. They remain explicitly unaccounted for in training coverage; none have been silently removed or assigned synthetic detections. The controller correctly returned `needs_review` rather than success. Both GPU and controller functions now show zero running/queued inputs and zero containers. [Outcome record](results/overnight_outcome.json), [synced W&B run](https://forge.coreweave.com/wandb/nathanteverett/3d-reconstruction/runs/lwrq7nux).

December billing currently reports $29.9691 metered usage, $29.96 credits applied, and $0 billed; separate network/storage allowances cover the small difference. That leaves approximately $0.04 against the $30 monthly allowance, subject to reporting delay. No additional extraction job was started by this status check. The next recovery work is to retry the failed download and inspect the seven detection failures before discussing any change to missing-detection handling. The frozen frontend and split remain unchanged.

### Failure recovery and visual review — 2026-12-01

The user authorized retrying the failed download and viewing the frames where person detection failed. All eight affected source videos were downloaded locally with original ZIP lengths/CRC verified. Seven clips were decoded sequentially and their frame counts/rates verified; each first logged failure and its ±5-frame neighbors were saved privately. [Display-only contact sheet](cache/failure_review_2026-12-01/failed_detection_frames.png), [full frames](cache/failure_review_2026-12-01/full_frames_overview.png). Images and raw data remain outside GitHub/W&B.

**Observed:** the athlete is still visible in all seven first-failure frames. Six show a bent/low or falling posture; the remaining frame shows an upright skating pose. The images alone do not establish detector score distributions, precise causes, or complete missing-detection runs. These are first failures, because extraction stopped at the first miss in each clip. [Aggregate review](results/detection_failure_review.json).

The single-clip follow-on CUDA extraction retry used the unchanged frozen source, contract and batch size, one worker, a 100-second subprocess bound and 120-second function bound. It timed out without adding the recovered video to the pose cache. The retry output directory was absent after termination; the target full-cache file is absent. **The video download is recovered; reconstruction inputs for that clip are still pending.** Coverage remains 5,146/5,154 clips. [Retry outcome](results/download_retry_2026_12_01.json).

After this attempt Modal reports $30 credits applied and $0.04 billed, subject to reporting delay; the retry app is stopped and no GPU tasks remain. No account billing limit was changed. No further cloud retry was started.

**Proposal for discussion:** retain these difficult movements and inspect sub-threshold detector boxes and full missed-detection runs on training/validation clips before choosing a fallback. Possible recovery policy is still open. No confidence threshold, tracker, interpolation rule, clip exclusion, or input/target schema change has been adopted. Test imagery is inspected diagnostically, not used to tune the detector policy.

### Local retry scope — 2026-12-01

The user proposed retrying the affected clips on the Mac. Run one local diagnostic using the same pinned RT-DETR/ViTPose weights, float32 and 0.30 detector threshold. Use batch 8, previously benchmarked locally, and the same deterministic CPU processors. This differs from CUDA/batch 16 and is explicitly a diagnostic comparison, not an identical replay. The eight downloaded clips contain 1,743 frames; prior local throughput projects roughly 8–10 minutes before startup/variation. Bound the diagnostic to 20 minutes after input preparation.

Scan every frame in all eight clips, record missed-detection runs and lower-score person candidates for inspection, and attempt full pose extraction for the recovered download clip only. Save any successful MPS pose result separately as a candidate, with device/source provenance. Do not modify or merge into the CUDA cache. No threshold, interpolation, crop fallback, exclusion, or training decision is adopted. Test imagery may be inspected but must not drive policy tuning. Source footage and per-frame coordinates remain private; aggregate results/source/plan are versioned in W&B.

### Local retry outcome — 2026-12-01

Completed all 1,743 frames in **450.2 seconds (7.5 minutes)** on the Mac. The recovered download clip produced all 250 frames of 2D poses, with finite inputs/targets, full target validity, verified output hash and exact hip-midpoint centering. Its MPS candidate cache stays separate; the CUDA cache remains unchanged. [Candidate checks](results/local_recovered_cache_check.json).

All seven originally reported failed frames also failed locally at the same 0.30 threshold. Across those seven clips, the full scan found **24 missed frames in nine gaps; maximum length 8 frames / 0.133 seconds**. This supports treating the failures as detection problems rather than cloud execution problems. MPS/batch-8 scores are not claimed equal to CUDA/batch-16 scores. [Detailed metrics](results/local_failure_retry_2026_12_01.json), [summary](results/local_failure_retry_summary.json), [score timelines](cache/local_failure_retry_2026-12-01/score_timelines.png).

Visual inspection of the [highest-scoring sub-threshold candidates](cache/local_failure_retry_2026-12-01/local_candidate_boxes.png) shows several boxes on rink objects/background instead of the athlete. Blindly accepting the top low-score box is therefore unsupported by this inspection. **Proposal only:** evaluate interpolation of a person crop box across short, bracketed gaps, then run frozen ViTPose on the actual images. This would estimate the crop, not synthesize joint coordinates. Exact gap bounds, endpoint quality checks, treatment of remaining failures, and whether to accept the separate MPS candidate require discussion. Do not tune these choices using the test clip.

No detector threshold, crop recovery, input imputation, filtering, split change, new training, or additional cloud compute was introduced. The first local launch failed before inference because its model-cache path initialized too late; import order was corrected, the failed setup was preserved privately, and the completed run used the existing pinned weights.

### Preparation completed while waiting

- Implemented the agreed uniform recording-group → camera → contiguous-window sampler, with deterministic seeds and restorable random-generator state. Three tests verify weighting despite unequal cameras/durations, partition rejection, contiguous boundaries, missing-label preservation, and corrupt-cache rejection.
- Added a bounded-memory cache loader and full-coverage audit. Identity, extraction contract, hashes, shapes, frame counts/rates, input finiteness, and valid targets are checked. Missing/corrupt clips and windows with no supervision are reported explicitly; none are silently removed. All three pilot clips/759 frames pass.
- Screened all 5,154 manifest entries: no duplicate clip IDs, partition inconsistencies, or cross-partition raw size/CRC duplicates. There are **91 repeated source-name keys across partitions; 87 also have overlapping numerical frame ranges**. These are review candidates, not established duplicate performances. Private identities stay in the cache. The [aggregate audit](results/split_preparation.json) does not certify split independence. The [paper, Section 3.2](https://arxiv.org/html/2503.07499v3#S3.SS2) states the 60/20/20 ratio but does not resolve these filename identities; content/source provenance checks remain necessary.
- Benchmarked the existing 799,363-parameter model on the three cached training views using the new loader/sampler: **35.86 ms/update**, approximately **6.0 minutes per 10,000 updates** before evaluation. Forward processing of all 681 pilot windows took 2.07 seconds; extrapolating every overlapping validation window gives **13.4 minutes per validation pass before stitching/metrics**. The pilot fits in memory, so full-cache I/O still requires a measurement. Benchmark weights were discarded; no learning result is claimed. [Measured record](results/mac_training_preparation_pilot.json).

**Still open before training:** complete cache coverage and source-overlap review; full-working-set Mac benchmark; bounded training-update budget; validation frequency, prediction stitching/coverage, metric aggregation and checkpoint-selection rule. No new architecture, augmentation, label filtering, or split assignment was adopted during preparation. The serial-experiment policy remains in force.

1. Benchmark the unchanged frozen frontend on representative training views, including rotation handling; record GPU/runtime/cost and verify decoded outputs.
2. Extract and cache all eligible release detections, with resumable per-clip outputs and an explicit failure/coverage report. Ground-truth coordinates do not provide detector inputs or person boxes.
3. Verify grouping, mappings, valid targets, and decoded-frame agreement; freeze a full manifest. Sampling operates on contiguous windows; no independent frame split or shuffled frame order.
4. Benchmark the actual full-set training/evaluation workload on the Mac and freeze a run configuration, including the bounded update budget, sampling distribution, checkpoint selection, and evaluation coverage. These operational details are not replaced by the old one-clip 5,000-update budget.
5. Execute one full-set baseline, version it in W&B, report training and validation errors and per-movement coverage, and evaluate the chosen checkpoint on test only after selection. Compare scope and generalization with E01 without treating training-clip RMSE as a held-out baseline.

This preparation record does not claim the full experiment has run. Architectural changes still require discussion; the user has authorized progressing the full-set experiment and finding the cheapest suitable cloud compute.

The user also expressed interest in a separate experiment using remaining credits after reviewing this baseline. Preserve serial experimentation: no second experiment has been selected or launched. The planned context-window comparison remains an early candidate, with a freshly initialized model at each context length; choose its scope after reviewing E10 evidence and remaining compute allowance.
