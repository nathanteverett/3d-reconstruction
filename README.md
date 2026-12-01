# Monocular 3D athletic motion reconstruction

A research and learning project: independently implement a spatiotemporal transformer that reconstructs athletic motion from frozen 2D pose detections. Architectural proposals and experiments are discussed and run one at a time.

[Roadmap and decision record](ROADMAP.md) · [Current experiment plan](experiments/E01/PLAN.md) · [500 vs 5,000 update comparison](experiments/E01/COMPARISON_500_5000.md)

## Current model

Monocular video → frozen RT-DETR person crops → frozen ViTPose-B coordinates/confidence → independently implemented full joint-time attention encoder → root-relative, camera-frame 3D joint coordinates for every input frame.

The E01 pilot uses 27 frames, 13 joints (12 body points plus an ear-midpoint head), four blocks, width 128, four heads, learned joint/time embeddings, and a shared coordinate regression head. Attention is bidirectional. Inputs have shape `[batch, time, joints, 3]`, where the last axis is `(x, y, confidence)`; outputs have the same shape with `(X, Y, Z)` in metres. Training uses coordinate MSE. Model size: 799,363 parameters.

## Results so far

| Same one-clip training task | 500 updates | 5,000 updates |
| --- | ---: | ---: |
| Coordinate RMSE | 92.99 mm | 26.69 mm |
| Head coordinate RMSE | 54.28 mm | 21.65 mm |
| Training and evaluation, local M1 | 20.6 seconds | 191.2 seconds |

The first 500 updates reproduced the original weights and predictions exactly. Errors are measured over 186 unique training frames after averaging overlapping predictions. This is a fitting/feasibility check, **not held-out accuracy or an attention-mechanism comparison**. Coordinate RMSE is not MPJPE. The fixed final score is reported even though update 3,000 scored 24.79 mm. Cloud spending: $0.

[Interactive W&B comparison](https://forge.coreweave.com/wandb/nathanteverett/3d-reconstruction/reports/E01-%E2%80%94-500-vs-5%2C000-updates--VmlldzoxODM4MzQxOQ==)

![Training curves and final per-joint errors](experiments/E01/results/byjg58al/comparison.png)

W&B contains metrics and the comparison report. The 5,000-update checkpoint upload stalled; its verified local copy and SHA256 are recorded in the [result snapshot](experiments/E01/results/README.md).

## Working locally

The recorded environment is Python 3.12 with Apple MPS. The [dependency snapshot](experiments/E01/environment.lock.txt) records the actual experiment environment; it is not a portable packaging guarantee.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r experiments/E01/environment.lock.txt
.venv/bin/python -m unittest discover -s tests -v
```

The four tests cover bidirectional influence, masked-target gradients, separate context tables, and evaluation over unique frames. They do not require data, W&B authentication, or GPU access. Training/preparation currently require MPS and W&B, with exact model revisions in [frontend_versions.json](experiments/E01/frontend_versions.json).

The dataset is **not included**. Obtain AthletePose3D through its [official release](https://github.com/calvinyeungck/AthletePose3D), subject to its terms. The existing pilot expects raw clip files beneath `analysis/data_audit_2026-11-30/samples/raw/` and the release's `rig.json` and `cam_param.json` beneath `analysis/data_audit_2026-11-30/reference/`. The [sample manifest](analysis/data_audit_2026-11-30/raw_sample_manifest.json) identifies the inspected files and hashes. Preparing a new cache requires the original source files; cloning this repository alone does not provide a training-ready dataset.

The E01 scripts separate frontend download (`download_frontend.py`), preparation (`prepare.py`), training (`train.py`), local rendering (`visualize.py`), and reporting (`compare_runs.py`). Preparation/training create W&B runs; they are not installation steps. Preserve original preparation manifests and historical configurations when discussing a new experiment.

## Repository contents

- `src/reconstruction/`: independent encoder and masked position loss.
- `tests/`: consequential model and evaluation checks.
- `experiments/E01/`: scripts, configurations, preserved plan revisions, and reports.
- `experiments/E01/results/`: small, checked-in metrics, run references, hashes, and scalar charts.
- `analysis/data_audit_2026-11-30/`: inspection scripts, summary findings, and source manifests.
- `ROADMAP.md`: agreed decisions, proposals, findings, and open questions.

Raw footage, labels, detector caches, copied dataset reference files, animations, model binaries, environment files, and W&B working directories remain local and are ignored. Historical reports may link to these local-only assets. W&B remains the experiment tracker; Git records the evolving source and planning documents.
