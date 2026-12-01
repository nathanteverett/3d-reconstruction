# A01 — Labeled-data sanity check

Historical inspection report. Dataset images, label excerpts, detailed measurements, and copied reference files are local-only and excluded from Git; their links work in the original workspace. Aggregate findings and source manifests are committed.

**Inspected:** five AthletePose3D clips, 1,119 frame-views, covering skating, running, and discus. This is a small sample, not a full-dataset quality check.

![Actual video labels and supplied 3D poses](figures/labeled_examples.png)

These are dataset labels, not model predictions. Cyan = supplied body points; orange = supplied head-region proxy; pink = midpoint of raw ear-region markers. The 3D poses are pelvis-centered for display.

“Raw” means the full released landmark set. The [skating source](https://github.com/ryota-skating/FS-Jump3D/blob/main/README.md) uses markerless Theia3D capture, so these are not necessarily physically measured marker locations.

| Finding | Why it matters |
| --- | --- |
| **Missing facial labels:** four eye/ear slots are NaN throughout the sample. | We need explicit target masking. |
| **Recoverable head information:** raw left/right ear-region markers are finite in every sampled frame, including running. | A consistent head aggregate looks feasible; its definition still needs agreement. |
| **Different head definitions:** the supplied proxy and ear midpoint differ by median distances of 35–67 mm across clips. | We cannot silently treat them as the same target. |
| **Rotation matters:** one running view requires the recorded 90° coordinate rotation. | Ignoring it produces a badly misplaced overlay. |
| **Genuinely difficult views:** shoulders can be 1.31 pixels apart while 322 mm apart in 3D; a wrist comes within 3.31 pixels of the image boundary. | Overlap and cropping deserve explicit checks. |
| **Schemas differ:** COCO exports are 2D; H36M exports are 3D world coordinates. Raw marker counts and ordering vary. | Map by each file’s marker names and handle coordinate conventions explicitly. |

![Actual edge cases and the effect of respecting rotation metadata](figures/edge_cases.png)

**What passed:** video/label frame counts and FPS match in all five clips. Sampled 3D values are finite, and body labels stay in frame after rotation handling. This does not establish anatomical accuracy everywhere.

**Before E01:** agree the head definition, masking, per-file mapping, and camera/root conventions. No cleaning rule or architecture change has been adopted.

[Measurements](sample_audit.json) · [Raw label excerpt](label_excerpt.csv) · [Sample hashes and provenance](raw_sample_manifest.json) · [Official dataset](https://github.com/calvinyeungck/AthletePose3D)
