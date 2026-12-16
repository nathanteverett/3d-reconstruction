# Motion Study

Turn a video of one person into a 3D skeleton you can play back, inspect and ask questions about, on your Mac.

![Motion Study reconstructing a throw in 3D alongside Motion chat, where an agent jumps to the flagged moment and highlights joints](docs/demo.webp)

*Phone video and 2D overlay (left), local 3D reconstruction (center), and Motion chat jumping to the flagged moment with highlighted joints (right).*

## Installation

You need an Apple-silicon Mac (M1 or later). The installer builds the app from source, so a few developer tools come first.

### 1. Install the prerequisites

You need the Xcode command-line tools, Python 3.12 or newer, Node 22 or newer, and Rust. Skip any you already have.

```sh
xcode-select --install
```

If you don't have [Homebrew](https://brew.sh), install it, then:

```sh
brew install python@3.12 node
```

Install Rust, then open a new Terminal window so `cargo` is on your path:

```sh
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
```

### 2. Clone and install

Clone the repository somewhere you'll keep it, then run the installer:

```sh
git clone https://github.com/nathanteverett/3d-reconstruction.git
cd 3d-reconstruction
./install.sh
```

The first run takes a while. It creates a Python environment, downloads PyTorch and the other dependencies along with two 2D pose models (about 2 GB on disk), and compiles the app. Leave about 4 GB free. Motion Study opens when it's done.

The Python environment and the app stay in the cloned folder. The 2D models go in the Hugging Face cache (`~/.cache/huggingface`), and your processed clips and settings in `~/Library/Application Support/dev.motionstudy.app`. Nothing is copied into Applications or installed system-wide.

You can rerun `./install.sh` at any time; it reuses what's already installed. Rerun it if you move the folder.

### 3. Open the app later

The app is built at `app/src-tauri/target/release/bundle/macos/Motion Study.app`. From the cloned folder:

```sh
open "app/src-tauri/target/release/bundle/macos/Motion Study.app"
```

To keep it in the Dock, Control-click its Dock icon while it's open and choose **Options > Keep in Dock**.

### 4. Set up Motion chat (optional)

[Motion chat](#motion-chat) runs Codex or Claude Code on your Mac. Install one of them and sign in once from Terminal.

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

## About

Motion Study is a research project in monocular 3D motion reconstruction: estimating how a person's joints move in 3D from ordinary single-camera video. It comes with a macOS app for viewing the results, a chat panel that lets an AI agent answer questions about a clip, and an MCP server so other agents can read the joint data. Video processing runs on your Mac, and your videos are never uploaded.

## Using Motion Study

### Processing a video

Click **Upload video** or drag a file onto the window, check the clip details, then click **Process video**. Most of the processing time goes to finding the person and their joints in each frame.

The model works best on clips with:

- one person, with the whole body in view
- a mostly still camera
- at least 87 frames (about 3 seconds at 30 fps)
- H.264 or HEVC video in an MP4, MOV or M4V file, which covers most phone videos

Once a clip is processed, you can play or scrub the video and its 2D joint overlay next to a 3D skeleton you can rotate. Select joints to see their positions and paths, or export a motion file. **Smooth overlay** steadies the 2D drawing using nearby past and future frames. It only changes what's drawn on screen; 3D positions, exports and agent data stay the same.

### Motion chat

Click **Open chat** and pick an agent, model and reasoning effort above the chat box. Type a question and press Return to send (Shift-Return adds a line). When a clip is open, each question carries the clip ID and the playhead time, so you can ask something like "Where is the right wrist at this frame?" The agent can read the joint positions and mark a moment on the timeline. Follow-ups continue the same conversation until you click **New chat** or close the app.

**Add agent** saves a named profile with a harness and optional instructions. Each profile remembers its model and effort between launches and keeps its own conversation while the window is open. **Hide chat** gives the viewer the whole window.

Chat uses the selected CLI and your sign-in for it. When you send a message, your question and any motion data the agent retrieves go to that provider.

### Connecting an external agent

Open **External agents** in the library and choose your client. For Claude Desktop or Cursor, click **Add to** and finish in that app. For Codex CLI or Claude Code, copy and run the command shown. To test the connection, ask your agent "Which clips are in my Motion Study library?"

For other clients, **Manual setup** shows the configuration for your machine. Clients that accept an `mcpServers` block can use:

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

The server has four tools: `list_motions`, `describe_motion`, `get_positions` and `show_moment`. `show_moment` jumps the open app to a timestamp and highlights the requested joints; it doesn't change the reconstruction. See the [agent guide](src/motion_tool/agent_guide.md) for details.

The library stays on your Mac. An agent connected this way can read joint data and, depending on the client's settings, may send tool results to its AI provider.

### Command line

The engine also runs from the cloned folder:

```sh
.venv/bin/motion probe /path/to/clip.mov
.venv/bin/motion run /path/to/clip.mov
.venv/bin/motion list
.venv/bin/motion doctor
```

## How it works

Two frozen, off-the-shelf models handle the 2D part: RT-DETR finds the person, and ViTPose-B gives 2D joint coordinates and a confidence for each. A separately trained 3D transformer then predicts each joint's 3D position relative to the hips.

The app's default 3D model is E11. It uses 13 joints, 87-frame windows, four blocks that alternate spatial and temporal attention (S→T→S→T), width 128 and four attention heads, for 807,043 parameters in all. Learned joint and time embeddings feed a shared coordinate regression head. Training combines position MSE, supervised velocity MSE and an acceleration-magnitude penalty. At inference, predictions from overlapping windows are averaged. The compact weights are in the repository.

E11 epoch 5 was chosen on December 8, 2026 in a blinded validation comparison. It is the E08 architecture trained without synthetic occlusion augmentation, and it hasn't been scored on the test split yet. See [model identity and results](docs/MODEL.md).

### Results

| Matched original-input validation metric | E08 | E11 (app default) |
| --- | ---: | ---: |
| Position coordinate RMSE | 47.60 mm | 47.09 mm |
| Mean joint position error | 56.63 mm | 56.00 mm |
| Position-error SD | 59.92 mm | 59.30 mm |
| Velocity coordinate RMSE | 642.24 mm/s | 641.21 mm/s |
| Velocity-error P99 | 2,006.59 mm/s | 1,997.29 mm/s |

Both models were scored on 1,152 validation clips (293,584 frames) from the AthletePose3D release. E11 drops E08's synthetic occlusion substitutions but keeps natural detection failures. The comparison uses a single seed, and the training hardware changed too, from MPS for E08 to CUDA for E11. The gains are small. They don't show that E11 handles unseen athletes better, and they aren't a matched comparison with published results. See [metric definitions and limitations](docs/MODEL.md) and the [research progression](docs/RESEARCH.md).

The test-split results so far are for earlier models and don't apply to E11. E08 epoch 5 scored 48.49 mm coordinate RMSE and 51.69 mm mean joint position error on 1,142 test clips (279,578 frames). Two short clips were excluded by the 87-frame rule, and the model was fixed before the test run. On the same frames, E07 scored 50.87 mm coordinate RMSE. Both models were selected on validation. See the [E08 test protocol](docs/MODEL.md#final-test-evaluation-december-7-2026) and the [E07/E08 comparison](docs/MODEL.md#matched-e07e08-test-comparison-december-7-2026), which also has mean errors, spread, tails and continuity metrics.

### Output format

Motion files (`motion/0.2`) store timestamps and joint positions in metres, relative to the midpoint of the hips. The x axis points right, y up and z toward the camera. Missing positions are `null`. Positions are stored to 0.1 mm, which says nothing about how accurate they are.

### Limitations

Motion Study doesn't measure global travel, jump height, forces or floor contact, and it handles one person at a time. Occlusion, camera motion, close-up framing and bad 2D detections can cause errors or sudden jumps. Detector confidence isn't a calibrated estimate of 3D accuracy, and personal videos have no reference 3D to check against. It's a research visualization and shouldn't be used for clinical or injury assessment.

## Development

```sh
.venv/bin/python -m unittest discover -s tests -p 'test_motion_tool.py' -v
.venv/bin/python -m unittest discover -s tests -p 'test_e11_lifter.py' -v
cd app
npm run check
npm test
npm run build
```

The app is built locally from the clone; there is no signed or notarized download. The [distribution guide](docs/DISTRIBUTION.md) also covers building an optional prebuilt demo archive and a code-only source archive without weights. Neither includes personal footage, local settings, training data or caches. [docs/RELEASE.md](docs/RELEASE.md) lists the release contents and the remaining hands-on checks.

[docs/RESEARCH.md](docs/RESEARCH.md) summarizes the research from the baseline to E11, and [docs/MODEL.md](docs/MODEL.md) has full model details and test tables. The repository has what you need to run the model, but not the data or full setup needed to retrain it.

## License and data

The project code is under the [Apache License 2.0](LICENSE). Third-party components keep their own terms; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) and [CITATION.cff](CITATION.cff).

AthletePose3D isn't included. Get it from its [official release](https://github.com/calvinyeungck/AthletePose3D) under its terms. The repository does include the compact E11 inference checkpoint (`src/motion_tool/weights/e11.pt`, 3.2 MB). It was trained on AthletePose3D, so check the dataset's terms before reusing the weights. The code-only source archive leaves out all weights.
