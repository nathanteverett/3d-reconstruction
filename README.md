# Motion Study

Turn a video of one person into a moving 3D skeleton, then explore it in a local desktop app or through your own AI agent. This is an independent monocular motion-reconstruction research project, with a working macOS app. Everything runs on your Mac; your videos are not uploaded.

## What you can do

- Open an H.264 or HEVC video in MP4, MOV or M4V format.
- Watch the video and 2D joint overlay beside a rotatable 3D skeleton on the same timeline.
- Use **Smooth overlay** for a steadier 2D drawing. It uses past and future frames for display only; reconstruction inputs, 3D positions, exports and agent data remain unchanged.
- Select joints to inspect their positions and paths, or export a motion file.
- Ask questions in **Motion chat** beside the viewer using Codex or Claude Code.
- Connect an MCP-capable agent to inspect joint data and point the app to moments of interest.

## Quick start

Motion Study runs on an Apple-silicon Mac (M1 or later). You install it by cloning this repository and running its installer, which builds the app on your Mac.

### 1. Install the prerequisites

You need the Xcode command-line tools, Python 3.12 or newer, Node 22 or newer, and Rust. Skip anything you already have.

```sh
xcode-select --install
```

Install [Homebrew](https://brew.sh) if you don't have it, then:

```sh
brew install python@3.12 node
```

Install Rust, then open a new Terminal window so it is on your path:

```sh
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
```

### 2. Install Motion Study

Clone the repository into a folder you intend to keep and run the installer:

```sh
git clone https://github.com/nathanteverett/3d-reconstruction.git
cd 3d-reconstruction
./install.sh
```

The first run is the slow one. It creates a Python environment, downloads PyTorch and the other dependencies plus the two 2D pose models (about 2 GB on disk), then compiles the desktop app. Leave about 4 GB of free disk space. The Python environment and app stay inside the cloned folder. The 2D models go in the standard Hugging Face cache (`~/.cache/huggingface`), and your processed clips and settings in `~/Library/Application Support/dev.motionstudy.app`. Nothing is copied into Applications or installed system-wide. When it finishes, Motion Study opens.

Running `./install.sh` again is safe: it reuses what is already installed. Run it again if you move the folder.

### 3. Open a video

Click **Upload video** (or drag a file onto the window), check the clip details, then click **Process video**. Good clips have:

- one person, with the whole body in view;
- a mostly still camera;
- at least 3 seconds of footage (the model needs 87 frames);
- H.264 or HEVC video in an MP4, MOV or M4V file. Most phone videos qualify.

Processing runs locally; finding the person and their joints in each frame takes most of the time. When it finishes, play or scrub the video and the 3D skeleton together.

### 4. Set up Motion chat (optional)

Motion chat lets you ask questions about the open clip. It uses an AI coding agent that you install and sign in to yourself: Codex or Claude Code. Install either one, then run it once in Terminal to sign in.

Codex:

```sh
npm install -g @openai/codex
codex login
```

Claude Code:

```sh
curl -fsSL https://claude.ai/install.sh | bash
claude
```

Then click **Open chat** in the app and pick the agent above the chat box. See [Chat in Motion Study](#chat-in-motion-study) for how it works.

### 5. Open the app again later

The installer builds the app inside the cloned folder at `app/src-tauri/target/release/bundle/macos/Motion Study.app`. To open it again, run this from the folder:

```sh
open "app/src-tauri/target/release/bundle/macos/Motion Study.app"
```

To keep it handy, open the app, then Control-click its Dock icon and choose **Options → Keep in Dock**.

## Chat in Motion Study

Type a question in **Motion chat** and press Return to send. Shift-Return adds a line. With a clip open, each question includes its ID and the current playhead time. For example, ask “Where is the right wrist at this frame?” The selected agent can inspect the joint positions and mark a moment on the timeline. Follow-up questions share the conversation until you choose **New chat** or close the app.

Pick an agent, model and reasoning effort above the chat. **Add agent** saves a named profile with a harness and optional instructions. Each profile remembers its model and effort across launches and keeps its own conversation while the window is open.

Chat uses the selected local CLI and its sign-in. Questions and retrieved motion data go to the selected provider when you send a message. **Hide chat** gives the viewer the full window.

## Connect an external agent

Open **External agents** in the library and choose your client. For Claude Desktop or Cursor, click **Add to** and finish installation in that app. For Codex CLI or Claude Code, copy and run the command shown. To check the connection, ask your agent “Which clips are in my Motion Study library?”

**Manual setup** provides the configuration for this computer. Clients that accept an `mcpServers` configuration can use:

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

## Command line

The engine also works from the cloned folder:

```sh
.venv/bin/motion probe /path/to/clip.mov
.venv/bin/motion run /path/to/clip.mov
.venv/bin/motion list
.venv/bin/motion doctor
```

## Model and results

The app uses **E11 by default**: an 87-frame, bidirectional transformer with alternating spatial and temporal attention. The repository includes its compact inference weights. Processing happens locally; training data and personal footage are not included.

**Model selected December 8, 2026:** E11 epoch 5 uses the E08 architecture without synthetic occlusion augmentation. It was selected in a blinded validation comparison. E11 has not yet been scored on the test split. [Model identity and results](docs/MODEL.md).

Video → frozen RT-DETR person detection → frozen ViTPose-B 2D coordinates and confidence → independent 3D transformer → root-relative 3D joint positions.

E11 uses 13 joints, 87-frame windows, four S→T→S→T blocks, width 128 and four attention heads. It has 807,043 parameters. Learned joint and time embeddings feed a shared coordinate regression head. Training combines position MSE, supervised velocity MSE and an acceleration-magnitude penalty. Predictions from overlapping windows are averaged.

| Matched original-input validation metric | E08 | E11 (app default) |
| --- | ---: | ---: |
| Position coordinate RMSE | 47.60 mm | 47.09 mm |
| Mean joint position error | 56.63 mm | 56.00 mm |
| Position-error SD | 59.92 mm | 59.30 mm |
| Velocity coordinate RMSE | 642.24 mm/s | 641.21 mm/s |
| Velocity-error P99 | 2,006.59 mm/s | 1,997.29 mm/s |

Both models cover 1,152 validation clips / 293,584 frames from the supplied AthletePose3D release. E11 removes E08's synthetic occlusion substitutions while retaining natural detection failures. This single-seed comparison also changes training hardware from MPS to CUDA. The small gains do not establish unseen-athlete robustness or a matched literature result. [Metric definitions and limitations](docs/MODEL.md) · [Research progression](docs/RESEARCH.md)

**Historical E08 test (not E11):** E08 epoch 5 scored **48.49 mm coordinate RMSE** and **51.69 mm mean joint position error** on 1,142 test clips / 279,578 frames. Two short clips were excluded by the same 87-frame rule. Model selection was fixed before evaluation. [Test protocol, coverage and metrics](docs/MODEL.md#final-test-evaluation-december-7-2026).

**Matched E07 comparison:** on those same test frames, E07 scored 50.87 mm coordinate RMSE versus E08's 48.49 mm. Both frozen models were selected using validation. [Mean errors, SD, tails and continuity metrics](docs/MODEL.md#matched-e07e08-test-comparison-december-7-2026).

## What the output means

The motion file (`motion/0.2`) stores timestamps and joint positions in metres, relative to the midpoint of the hips. File axes are x right, y up and z toward the camera. Missing positions are `null`. The 0.1 mm storage resolution is not an accuracy claim.

This reconstruction does not measure global travel, jump height, forces or contact with the floor. It handles one person; occlusion, camera motion, close-up views and incorrect 2D detections can cause errors or jumps. Detector confidence is not a calibrated 3D accuracy estimate. There is no reference 3D for informal personal-video demos. This is a research visualization, not a clinical or injury-assessment tool.

## Development and distribution

```sh
.venv/bin/python -m unittest discover -s tests -p 'test_motion_tool.py' -v
.venv/bin/python -m unittest discover -s tests -p 'test_e11_lifter.py' -v
cd app
npm run check
npm test
npm run build
```

Install from a Git clone; the app is built locally and is not a signed or notarized download. [Release contents and final hands-on checklist](docs/RELEASE.md). The [distribution guide](docs/DISTRIBUTION.md) also covers an optional prebuilt local demo archive and a code-only source archive without weights. All exclude personal footage, local settings, training data and caches.

The research progression from baseline to E11 is summarized in [docs/RESEARCH.md](docs/RESEARCH.md), with full model details and test tables in [docs/MODEL.md](docs/MODEL.md). This repository is an inference and demo distribution, not a complete training reproduction kit.

## License and data

Project code uses the existing [Apache License 2.0](LICENSE). Third-party components retain their own terms; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) and [CITATION.cff](CITATION.cff). Obtain AthletePose3D from its [official release](https://github.com/calvinyeungck/AthletePose3D) under its stated terms. The dataset is not distributed. The repository includes the compact E11 inference checkpoint (`src/motion_tool/weights/e11.pt`, 3.2 MB). It was trained on AthletePose3D; check that dataset's terms before reusing the weights. The separate code-only archive excludes all weights.
