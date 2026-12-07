# Motion Study

Turn a video of one person into a moving 3D skeleton, then explore it in a local desktop app or through your own AI agent. This is an independent monocular motion-reconstruction research project, with a working macOS demo.

The demo uses **E08 by default**: an 87-frame, bidirectional transformer with alternating spatial and temporal attention. The local demo package includes its inference weights and the macOS app. Processing happens locally; training data and personal footage are not included.

**Final model selected December 7, 2026:** five additional training epochs did not improve validation position error, so E08 epoch 5 remains the release model. The current research phase is complete. [Model selection and results](docs/MODEL.md#final-model-selection-december-7-2026).

[Release contents and final hands-on checklist](docs/RELEASE.md).

## What you can do

- Open an H.264 or HEVC video in MP4, MOV or M4V format.
- Watch the video and 2D joint overlay beside a rotatable 3D skeleton on the same timeline.
- Use **Smooth overlay** for a steadier 2D drawing. It uses past and future frames for display only; reconstruction inputs, 3D positions, exports and agent data remain unchanged.
- Select joints to inspect their positions and paths, or export a motion file.
- Connect an MCP-capable agent to inspect joint data and point the app to moments of interest.

## Install and open

Use the local **Motion Study macOS demo** archive on an Apple-silicon Mac with Python 3.12 or newer. Extract it into a folder you intend to keep, then double-click **Install Motion Study.command**. Or run this from that folder:

```sh
./install.sh
```

Installation prepares the Python engine, downloads any missing dependencies and pinned 2D models, selects the included E08 model, and opens the app. Existing packages and cached models are reused. No model selection, checkpoint path or training is required.

Once the app opens, choose a video and connect your agent. E08 needs at least 87 frames and reconstructs complete, overlapping windows. This is an offline video tool; 2D pose extraction is the main processing cost.

The installer keeps the engine in this folder and saves its location for the app. If you move the folder later, run the installer again. It does not install system tools or copy files into Applications. The ready-made demo contains the native app, so Node and Rust are unnecessary for installation. A source checkout can use the same installer but needs Node 22, Rust and the macOS development tools to build the app.

The engine also works from the installed folder:

```sh
.venv/bin/motion probe /path/to/clip.mov
.venv/bin/motion run /path/to/clip.mov
.venv/bin/motion list
.venv/bin/motion doctor
```

## Connect your agent

Open **Connect an agent** in Motion Study for the exact configuration for your computer. Clients that accept an `mcpServers` configuration can use:

```json
{
  "mcpServers": {
    "motion-study": {
      "command": "/absolute/path/to/project/.venv/bin/python",
      "args": ["-m", "motion_tool", "mcp"]
    }
  }
}
```

The tools are `list_motions`, `describe_motion`, `get_positions` and `show_moment`. The last tool moves the open app to a timestamp and highlights requested joints; it does not change the reconstruction. See the [agent guide](src/motion_tool/agent_guide.md).

The library lives locally. An agent can read joint data through this connection and may send its tool results to its AI provider, according to that client's configuration. Video is not uploaded by the processing pipeline.

## Model and results

Video → frozen RT-DETR person detection → frozen ViTPose-B 2D coordinates and confidence → independent 3D transformer → root-relative 3D joint positions.

E08 uses 13 joints, 87-frame windows, four S→T→S→T blocks, width 128 and four attention heads. It has 807,043 parameters. Learned joint and time embeddings feed a shared coordinate regression head. Training combines position MSE, supervised velocity MSE and an acceleration-magnitude penalty. Predictions from overlapping windows are averaged.

| Matched validation metric | E07: 27 frames | E08: 87 frames |
| --- | ---: | ---: |
| Position coordinate RMSE | 48.39 mm | **47.60 mm** |
| Mean joint position error | **56.36 mm** | 56.63 mm |
| Velocity coordinate RMSE | 646.31 mm/s | **642.24 mm/s** |
| Velocity-error P99 | 2,072.42 mm/s | **2,006.59 mm/s** |
| Training, validation and final comparison | **6.45 hours** | 20.39 hours |

Both models were scored on the same 1,152 validation clips / 293,584 frames from the supplied AthletePose3D release. E08 completed five epochs; epoch 5 was selected by validation coordinate RMSE. This is a one-seed validation comparison, not E08 test-set accuracy or a matched literature benchmark. Longer context improved several error tails, while average joint position error and jerk tails were slightly worse. [Metric definitions and limitations](docs/MODEL.md) · [E08 W&B run](https://forge.coreweave.com/wandb/nathanteverett/3d-reconstruction/runs/5d16a15b)

**Final frozen-model test:** E08 epoch 5 scored **48.49 mm coordinate RMSE** and **51.69 mm mean joint position error** on 1,142 test clips / 279,578 frames. Two short clips were excluded by the same 87-frame rule. Model selection was fixed before evaluation. [Test protocol, coverage and metrics](docs/MODEL.md#final-test-evaluation-december-7-2026).

**Matched E07 comparison:** on those same test frames, E07 scored 50.87 mm coordinate RMSE versus E08's 48.49 mm. Both frozen models were selected using validation. [Mean errors, SD, tails and continuity metrics](docs/MODEL.md#matched-e07e08-test-comparison-december-7-2026).

## What the output means

The motion file (`motion/0.2`) stores timestamps and joint positions in metres, relative to the midpoint of the hips. File axes are x right, y up and z toward the camera. Missing positions are `null`. The 0.1 mm storage resolution is not an accuracy claim.

This reconstruction does not measure global travel, jump height, forces or contact with the floor. It handles one person; occlusion, camera motion, close-up views and incorrect 2D detections can cause errors or jumps. Detector confidence is not a calibrated 3D accuracy estimate. There is no reference 3D for informal personal-video demos. This is a research visualization, not a clinical or injury-assessment tool.

## Development and distribution

```sh
.venv/bin/python -m unittest discover -s tests -p 'test_motion_tool.py' -v
.venv/bin/python -m unittest discover -s tests -p 'test_e08_lifter.py' -v
cd app
npm run check
npm test
npm run build
```

The [distribution guide](docs/DISTRIBUTION.md) covers two separate artifacts: an installable local macOS demo with E08 inference weights, and a code-only source archive without weights. Both exclude personal footage, local settings, training data and caches. The local demo has not been published and is not a signed/notarized public installer.

The full research checkout retains architectural decisions in `ROADMAP.md`, the demo plan in `DEMO_ROADMAP.md` and historical plans under `experiments/`. Those records are preserved separately from the demo source archive. Experiment numbers are assigned when runs launch; E02's historical E10 storage is retained for provenance. The source archive is an inference/demo distribution, not a complete training reproduction kit. [Full research repository](https://github.com/nathanteverett/3d-reconstruction)

## License and data

Project code uses the existing [Apache License 2.0](LICENSE). Third-party components retain their own terms; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) and [CITATION.cff](CITATION.cff). Obtain AthletePose3D from its [official release](https://github.com/calvinyeungck/AthletePose3D) under its stated terms. The dataset is not distributed. The local demo includes the compact E08 inference checkpoint; the separate code-only archive excludes all weights. A public checkpoint release has not been made.
