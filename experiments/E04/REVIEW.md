# E04 — brief results review

Five matched epochs, 27-frame context, unchanged architecture and position loss. Epoch 5 selected. All 1,154 validation clips / 293,753 frames; no test use.

| Original-input metric (lower is better) | E02 | E04 |
| --- | ---: | ---: |
| Coordinate RMSE (mm) | 50.12 | 51.50 |
| Mean joint-distance error (mm) | 57.75 | 58.75 |
| Joint-distance error SD (mm) | 64.82 | 67.12 |
| Position-error P95 (mm) | 146.73 | 149.23 |
| Position-error P99 (mm) | 294.35 | 302.62 |
| Velocity coordinate RMSE (mm/s) | 731.74 | 732.29 |
| Mean joint-velocity error (mm/s) | 533.52 | 526.35 |
| Velocity-error P99 (mm/s) | 3200.71 | 3191.61 |

For joints geometrically covered by synthetic image patches:

| Occluded-input metric | E02 | E04 |
| --- | ---: | ---: |
| Coordinate RMSE (mm) | 66.96 | 66.20 |
| Position-error SD (mm) | 90.02 | 89.87 |
| Position-error P99 (mm) | 331.67 | 314.81 |
| Velocity coordinate RMSE (mm/s) | 1831.32 | 1775.51 |
| Velocity-error P99 (mm/s) | 6593.70 | 5726.96 |

E04 modestly improves synthetic-occlusion errors, particularly the velocity tail, while worsening original-input position error. It does not tighten overall position-error spread. SD and percentiles describe Euclidean reference-error magnitudes, not actual motion or visual jitter. Mean distance and coordinate RMSE use different definitions and should not be compared as interchangeable scores.

This is a matched-budget exploratory result, not a convergence or significance claim. Only one seed was tested. Short image patches do not establish recovery from long out-of-view intervals or naturally occluded joints without visibility labels. The personal-video comparison has no 3D reference and remains qualitative.

The completed personal comparison uses identical raw 2D inputs. Two fixed wrist jumps shrink from 514.3 to 192.0 mm and from 467.2 to 126.0 mm; the final ankle jump changes little (196.6 to 188.2 mm), and the out-of-view ending still fails. These displacements are not reference errors. [Full video](cache/personal_comparison/IMG_6066_E02_vs_E04.mp4) · [Half-speed ending](cache/personal_comparison/IMG_6066_jumps_half_speed.mp4) · [Motion diagnostics](cache/personal_comparison/REPORT.md).

The subsequently authorized held-out test follow-up evaluated the same frozen epoch-5 checkpoint once, with original cached inputs. All 1,144 clips / 279,748 frames were included: **E04 51.5951 mm versus E02 51.6543 mm coordinate RMSE** (−0.115%, essentially unchanged in this single-run comparison). E04 test velocity RMSE is 784.98 mm/s; E02 test velocity/tail counterparts were not recorded in its original test run. No training or checkpoint selection used these test results. [Test report](cache/test_evaluation/REPORT.md) · [Test W&B](https://forge.coreweave.com/wandb/nathanteverett/3d-reconstruction/runs/ba0c5551).

The requested metric-completion follow-up now supplies the missing E02 test counterparts, while reusing E04 outputs:

| Original test error metric | E02 | E04 |
| --- | ---: | ---: |
| Position SD (mm) | 70.89 | 70.57 |
| Position P99 (mm) | 330.87 | 335.72 |
| Velocity coordinate RMSE (mm/s) | 786.76 | 784.98 |
| Velocity SD (mm/s) | 1222.58 | 1224.50 |
| Velocity P99 (mm/s) | 3873.46 | 3782.99 |

These small, mixed changes do not establish broad improvement in error spread. [Complete position/velocity table](cache/test_distribution/REPORT.md) · [Comparison W&B](https://forge.coreweave.com/wandb/nathanteverett/3d-reconstruction/runs/bf36fa85).

[Exact results](runs/2a69d9a3/comparison.json) · [Executed plan](PLAN.md) · [W&B](https://forge.coreweave.com/wandb/nathanteverett/3d-reconstruction/runs/2a69d9a3)
