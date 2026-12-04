# Monocular 3D athletic motion reconstruction

A research and learning project: independently implement a spatiotemporal transformer that reconstructs athletic motion from frozen 2D pose detections. Architectural proposals and experiments are discussed and run one at a time.

[Model performance roadmap](ROADMAP.md) · [Demo, distribution, and agent roadmap](DEMO_ROADMAP.md) · [Demo build plan](DEMO_BUILD_PLAN.md) · [E02 baseline](experiments/E02/PLAN.md) · [500 vs 5,000 update comparison](experiments/E01/COMPARISON_500_5000.md)

Experiment numbers follow actual launches: **E01** is the one-clip fitting check; **E02** is the full-data baseline. Future ideas stay unnumbered in the roadmap. E02 replaces the former E10 label for the same run.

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

## Motion Study app

A local desktop app (Tauri, macOS on Apple silicon) that turns a video of one person into joint positions over time. You then ask questions about the motion in your own AI agent. Video, poses and results stay on your computer.

- **Upload:** MP4, MOV or M4V files with H.264 or HEVC video. Other files are refused with the reason.
- **Processing:** the frozen RT-DETR + ViTPose-B frontend finds the person and their 13 joints (about 3 frames per second on an M1), then the 3D model runs.
- **Evaluation:** the video with its 2D joint overlay beside a rotatable 3D skeleton, on one timeline. Selected joints show their position to 0.1 mm and their path in 3D.
- **Agent:** an MCP server lets any MCP-capable agent (Claude Desktop, Claude Code, Cursor, …) list clips, read joint positions and move the app to the moment it is talking about. Those moments appear as yellow markers on the timeline.

### Run it

Prerequisites: Python 3.12 or newer, Rust, Node 22.

```sh
./install.sh
```

This creates `.venv`, installs the engine, records it for the app, and asks before downloading the two pinned 2D pose models from Hugging Face (about 500 MB; `./install.sh --yes` skips the question). Run it again at any time; `.venv/bin/motion setup` repeats just the last two steps. Then start the app:

```sh
cd app && npm install && npm run tauri dev
```

The app has no settings of its own: if the engine isn't ready it shows the install command, and otherwise its one extra screen is "Connect an agent". The same engine works from the command line:

```sh
.venv/bin/motion probe clip.mov          # is this video accepted?
.venv/bin/motion run clip.mov            # process into the app's library
.venv/bin/motion list                    # processed clips
.venv/bin/motion doctor                  # environment checks
```

### Connect an agent

The app shows the exact configuration under "Connect an agent". For Claude Desktop, Cursor and other agents that read an `mcpServers` block:

```json
{"mcpServers": {"motion-study": {"command": "/path/to/.venv/bin/python", "args": ["-m", "motion_tool", "mcp"]}}}
```

The tools are `list_motions`, `describe_motion`, `get_positions` (a CSV table of joint positions over a chosen interval) and `show_moment`. All of them are read-only over the library, except `show_moment`, which asks the open app to jump to a time. The [agent guide](src/motion_tool/agent_guide.md) tells agents what the data means and what it cannot answer.

### Motion file

Each clip is saved as `motion.json` (schema `motion/0.2`): timestamps in seconds, then each joint's `[x, y, z]` per frame in metres to 4 decimals, hip-relative, with x right, y up and z toward the camera. `null` means unavailable. It also holds 2D pixel positions for the overlay. Use "Export motion file…" to save a copy. The layout is specified in [DEMO_BUILD_PLAN.md](DEMO_BUILD_PLAN.md).

### Plugging in a 3D model

The app ships with **no 3D model connected**: it shows 2D joints and an empty 3D pane until you plug one in. In this checkout, `.venv/bin/motion setup --model motion_tool.e02:create` connects the E02 baseline by reading its local checkpoint (`experiments/E02/runs/ba9b8d61/best.pt`) in place; set `MOTION_STUDY_CHECKPOINT` to use another checkpoint of the same architecture. A model is a small Python adapter that takes the frontend's `(T, 13, 3)` inputs and returns `(T, 13, 3)` positions; [src/motion_tool/lifting.py](src/motion_tool/lifting.py) documents the contract with an example. Connect it for the app with `.venv/bin/motion setup --model module:factory --model-path /folder/with/the/module` (`--model none` disconnects it), or pass `--lifter module:factory` to `motion run`. `--model debug-flat` exercises the 3D view with 2D joints on a plane; files it writes say they are not a reconstruction.

### Weights and data

The 3D reconstruction checkpoint trained in this project is **not distributed**. To produce one, obtain AthletePose3D from its [official release](https://github.com/calvinyeungck/AthletePose3D) under its non-commercial scientific research terms and follow the E02 preparation and training recipe. Cite the dataset when reporting results ([CITATION.cff](CITATION.cff)). The frontend models are downloaded from their original sources at pinned revisions; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

### Limits

Positions are relative to the hips, so travel, speed through space and jump height are not available. There is no floor or force data. The app handles one person per clip. 0.1 mm is storage resolution, not accuracy. Results on movements outside the training data are unvalidated, and the output is not suitable for clinical or injury assessment.

## Working locally

The recorded environment is Python 3.12 with Apple MPS. The [dependency snapshot](experiments/E01/environment.lock.txt) records the actual experiment environment; it is not a portable packaging guarantee.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r experiments/E01/environment.lock.txt
.venv/bin/python -m unittest discover -s tests -v
```

The model tests cover bidirectional influence, masked-target gradients, separate context tables, and evaluation over unique frames; `tests/test_motion_tool.py` covers the app's motion file, video checks, model plug-in point, pipeline, MCP tools and app bridge. None require data, W&B authentication, or GPU access; one check runs only when the local personal clip is present. Training/preparation currently require MPS and W&B, with exact model revisions in [frontend_versions.json](experiments/E01/frontend_versions.json).

The dataset is **not included**. Obtain AthletePose3D through its [official release](https://github.com/calvinyeungck/AthletePose3D), subject to its terms. The existing pilot expects raw clip files beneath `analysis/data_audit_2026-11-30/samples/raw/` and the release's `rig.json` and `cam_param.json` beneath `analysis/data_audit_2026-11-30/reference/`. The [sample manifest](analysis/data_audit_2026-11-30/raw_sample_manifest.json) identifies the inspected files and hashes. Preparing a new cache requires the original source files; cloning this repository alone does not provide a training-ready dataset.

The E01 scripts separate frontend download (`download_frontend.py`), preparation (`prepare.py`), training (`train.py`), local rendering (`visualize.py`), and reporting (`compare_runs.py`). Preparation/training create W&B runs; they are not installation steps. Preserve original preparation manifests and historical configurations when discussing a new experiment.

## Licence

The project's own code is licensed under the [Apache License 2.0](LICENSE). Model weights, datasets and footage are not included; third-party components keep their own terms ([THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)).

## Repository contents

- `src/reconstruction/`: independent encoder and masked position loss.
- `src/motion_tool/`: the app's Python engine: video checks, frozen 2D frontend, 3D model plug-in point, motion file, CLI and MCP server.
- `app/`: the Tauri desktop app (Rust shell in `app/src-tauri/`, Svelte interface in `app/src/`).
- `tests/`: consequential model and evaluation checks.
- `experiments/E01/`: scripts, configurations, preserved plan revisions, and reports.
- `experiments/E02/`: current full-data experiment; a compatibility link to its original E10 execution storage preserves the active run and checkpoint provenance.
- `experiments/E01/results/`: small, checked-in metrics, run references, hashes, and scalar charts.
- `analysis/data_audit_2026-11-30/`: inspection scripts, summary findings, and source manifests.
- `ROADMAP.md`: agreed decisions, proposals, findings, and open questions.
- `DEMO_ROADMAP.md`, `DEMO_BUILD_PLAN.md`: app and agent decisions and the build plan.

Raw footage, labels, detector caches, copied dataset reference files, animations, model binaries, environment files, and W&B working directories remain local and are ignored. Historical reports may link to these local-only assets. W&B remains the experiment tracker; Git records the evolving source and planning documents.
