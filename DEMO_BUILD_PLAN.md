# Demo build plan

Working plan for the desktop app, motion file and agent integration. Decisions behind it are recorded in [DEMO_ROADMAP.md](DEMO_ROADMAP.md). Research results and accuracy claims stay in the [model performance roadmap](ROADMAP.md).

**Status, 2026-12-03:** Phases 1–4 are implemented, and Phase 6 is partly done.
- **Built:** the motion file, the engine (with an empty 3D-model plug-in point while the model is in development), the desktop app and the MCP server with its app bridge.
- **Checks passed:**
  - Python tests: `tests/test_motion_tool.py`.
  - The engine's 2D detections on IMG_6066 are bit-identical to E02's cached frontend output.
  - In the running app, agent `show_moment` calls opened the clip, ringed the named joints and added timeline markers. Joint selection, frame stepping and 3D rotation also worked.
- **Not yet checked:** the processing screen's live display.
- **Remaining:** Phase 5 (agent walkthrough, demo recording) and the rest of Phase 6 (curating the release, clean-machine test).

## What we are building

```
                 ┌──────────────────── Tauri desktop app ────────────────────┐
 drop video ───► │ Intake ──► Processing (wait screen) ──► Evaluation        │
                 │              │  progress events          ▲  show_moment  │
                 └──────────────┼───────────────────────────┼───────────────┘
                                ▼                           │ local bridge
                    Python engine (motion run)              │
                                │                           │
                                ▼                           │
                     clip.motion.json ──► MCP server ◄──► user's agent (chat)
```

- **Desktop app (Tauri 2, macOS):** one window with three screens. Intake accepts a supported video. Processing shows staged progress while the engine runs. Evaluation shows the video with its 2D overlay beside a rotatable 3D skeleton on a shared timeline.
- **Engine:** the existing frozen pipeline as a Python command. It reports progress as JSON lines, and the app runs it as a child process.
- **Motion file:** joint positions over time, laid out so an agent can read them directly. No quality metrics.
- **MCP server:** the "plugin" an agent uses: read-only tools over the app's motion library, plus `show_moment`, which moves the open evaluation screen.
- **Chat:** the user's own MCP-capable agent (Claude Desktop, Claude Code, Cursor, …). The app ships no model and handles no API keys.

## Agreed decisions

| Topic | Decision |
| --- | --- |
| App | Tauri desktop app with intake → processing → evaluation screens. Designed deliberately (see Design direction). |
| Accepted video | `.mp4`, `.mov`, `.m4v` containing H.264 or HEVC (H.265) video, as recorded by phones and most cameras. Anything else is rejected at intake with a reason. Details in Phase 2. |
| Agent | User's choice, connected through a local MCP server. |
| Agent interface | MCP tools plus a short agent guide (field meanings, what cannot be answered). The motion file stays usable without the server. |
| Output content | Joint positions over time, presented plainly. No disagreement, window counts or 2D confidence in agent-facing output. No derived angles in v1. |
| Precision | Positions stored to **0.1 mm** (metres, 4 decimals). This is storage resolution, not accuracy: validation error is tens of millimetres. |
| 3D model | Empty plug-in point (`motion_tool.lifting`) until the model under development is ready. Built-in options: `none` (default: 2D only) and `debug-flat` (a labelled view test, not a reconstruction). A custom model is selected as `module:factory`. |
| Answer checking | No pass/fail rubric. Walkthrough testing records what agents did. |
| Weights | The trained checkpoint is **not distributed**. A local model is connected through the 3D-model plug-in point (`motion setup --model module:factory`). Frontend weights download from their original Hugging Face repos at pinned revisions (Apache-2.0), after a y/n question in `install.sh` / `motion setup`. The app has no settings screen; it shows the install command when the engine is not ready, and "Connect an agent". |
| Footage | Demo clips are recorded for the demo and not distributed. |
| Release | Code-only GitHub release with licence, README, citation and third-party notices (Phase 6). |

## Proposed defaults — confirm or change before the phase that uses them

| Item | Default | Phase |
| --- | --- | --- |
| Names | Python package `motion_tool` under `src/`; CLI `motion`; app folder `app/` | 1 |
| Axis convention in the file | x = image right, **y = up**, z = toward camera (right-handed; three.js default). The model's native y-down/z-away output is converted on export. | 1 |
| App ↔ engine | The app runs the engine from a project-managed Python environment (`uv`), not a frozen bundle. A bundle would carry torch and weigh over 1 GB, which a code-only release doesn't need. | 3 |
| Frontend stack | Tauri 2 + Svelte 5 + TypeScript + Vite; three.js used directly. Pin exact versions when scaffolding. | 3 |
| Motion library | `~/Library/Application Support/<app>/library/`: one folder per clip holding the motion file, a frontend cache and a link to the source video (no copy). "Export motion file…" saves a copy anywhere. | 3 |
| Clip length | Warn above 60 s with an estimated wait (2D stage ≈3.2 frames/s on an M1, so 60 s at 30 fps ≈ 9–10 min). No hard limit. | 3 |
| Processing new video from the agent | Not in v1. Videos enter through the app. | 4 |
| Platform | macOS on Apple silicon only for v1. Windows/Linux webviews differ in HEVC playback and are untested. | 3 |

## Phase 1 — Motion file v0.2

Replace the ad hoc `0.1-draft` export (`.cache/motion_review/motion.json`, no generating script in the repo) with a specified, tested format.

```json
{
  "schema": "motion/0.2",
  "producer": {"tool": "motion_tool 0.1.0", "model_run": "ba9b8d61", "checkpoint_sha256": "…"},
  "clip": {"duration_s": 29.905, "fps": 29.995, "frame_count": 898, "image_size": [1080, 1920],
           "time_source": "decoded presentation timestamps"},
  "coords": {"units": "m", "decimals": 4, "origin": "hip midpoint (moves with the body)",
             "x": "image right", "y": "up", "z": "toward camera"},
  "skeleton": {"joints": ["head", "left_shoulder", "…"], "head": "ear midpoint",
               "edges": [["left_shoulder", "left_elbow"], "…"]},
  "limits": ["Positions are relative to the hips: no travel distance, jump height or speed.",
             "No floor or gravity direction: 'up' is the camera's up.", "Single person."],
  "t": [0.0, 0.0333, "…"],
  "position": {"right_elbow": [[0.1693, 0.0312, -0.0421], null, "…"]},
  "image_2d": {"right_elbow": [[612.4, 980.1], null, "…"]}
}
```

- `position` is keyed by joint so a reader can pull one joint's trajectory directly. `null` marks an unavailable frame; its timestamp stays in `t`.
- `image_2d` holds frozen-detector pixel coordinates, in display orientation, for the overlay. The MCP tools omit it unless asked.
- Reader/writer in `motion_tool/motion_file.py`: validation (edges name real joints, array lengths match `t`, monotonic time), lookup by time, and slicing by joint and interval.
- Convert the existing prototype into v0.2 as the first fixture.

**Check:** unit tests for round trip at 0.1 mm, `null` handling, axis conversion, and a second fixture with a different skeleton (the DEMO_ROADMAP acceptance check) drawn from its own declared edges.

## Phase 2 — Engine

Turn `experiments/E02/infer_personal.py` (hard-coded `IMG_6066.MOV`, MPS-only, offline-only, pinned checkpoint path) into `motion_tool/pipeline.py` with two commands.

**`motion probe VIDEO`** runs before anything heavy and returns JSON: accepted or rejected with a reason, plus duration, frame rate, size, rotation and codec.

| Check | Accept | Reject message |
| --- | --- | --- |
| Extension | `.mp4`, `.mov`, `.m4v` (any case) | "This file type isn't supported. Use an MP4 or MOV video." |
| Video codec (container four-character code) | H.264 (`avc1`), HEVC (`hvc1`, `hev1`) | "This video uses a codec the app can't read (found: ProRes). Export it as H.264 or HEVC." |
| Decodes | First frame decodes; frame count > 27 | "The video is shorter than one second of motion…" / "The video couldn't be read." |
| Duration | Any; warn above 60 s with an estimated wait | — |

Both codecs decode in the engine (OpenCV's bundled FFmpeg, which already handled the HEVC `IMG_6066.MOV`) and play natively in the macOS webview, so no transcoding is needed. Audio is ignored. iPhone HDR (10-bit HEVC) must be tested in both decoding and playback.

**`motion run VIDEO [--lifter none|debug-flat|module:factory] [--device auto|mps|cuda|cpu] [--progress jsonl]`** (writes into the library; `--library DIR` overrides its location)

- Move the helpers it imports through `sys.path` edits (`choose_box`, `preprocess`) into the package. Leave experiment code unchanged.
- Keep the same person selection, 13-point aggregation, normalisation, 27-frame windows and overlap averaging. The tool must reproduce E02's frozen behaviour, not alter it.
- Frames without full window coverage become `null` (current behaviour). Changing the missing-input policy is a model question, outside this plan.
- Cache frontend output per video hash, so a re-run doesn't redo the 2D stage.
- **Progress protocol** (one JSON object per line on stdout): `stage` (`loading_models`, `detecting_2d`, `reconstructing_3d`, `writing`, `done`, `error`), `frame`/`total`, `elapsed_s`, `eta_s`, and every few frames a `preview` of the current 2D joints (normalised to the frame) for the wait screen. Errors carry a code and a user-facing message (no person found, no complete 27-frame segment, checkpoint mismatch).
- Cancellation: the app terminates the process; partial output is discarded.
- Packaging: `pyproject.toml` with a `motion` entry point. Runtime dependencies come from the E01 lock (torch, transformers, opencv-python-headless, numpy, pillow) plus `mcp`. W&B and matplotlib are not runtime dependencies.

**Check:** on IMG_6066, positions match the saved `reconstruction.npz` to 0.1 mm (local-only test, skipped when the clip is absent). `probe` tests cover each accept/reject row using tiny generated videos. Run once on a newly recorded clip from a clean environment.

## Phase 3 — Desktop app

### Screens

**First run, setup.** This happens once, before intake:
- Locate or create the Python environment.
- Download the two frontend models, showing their sizes.
- Choose the checkpoint file and verify that it loads.

Each step shows done or what to fix. Settings can reopen it later.

**Intake.** The whole window is a drop target. It holds only an "Upload video" button and one line naming the accepted formats, with no headline or tagline (user direction, 2026-12-03). On drop, `motion probe` runs; a rejection shows its message in place. An accepted clip shows its first frame, duration and estimated processing time, with a "Process video" button. Below that sits a list of previously processed clips, each opening straight to evaluation.

**Processing (wait screen).** The stages appear as a sequence with the current one active: loading models, finding the person and 2D joints (frame counter, ETA), reconstructing 3D, saving. The centre of the screen is the app's signature moment, described under Design direction. A "Cancel" button returns to intake. Errors stay on this screen with the engine's message and "Try another video". It moves to evaluation automatically on `done`.

**Evaluation.**
- Left pane: the video, with a canvas overlay of `image_2d` joints and edges, synced per frame (`requestVideoFrameCallback`).
- Right pane: a three.js skeleton built from the file's `edges`. Orbit, zoom and "Reset to camera view". Hip-origin axes and no floor, since the file has no ground plane.
- Shared timeline: play/pause, scrub, frame step and the current time. Agent-cited moments appear as markers that can be clicked back to.
- Joint panel: select joints to highlight them in both panes. The selected joint's position is shown to 0.1 mm.
- Agent status: "Agent connected" or setup instructions, with copyable config for Claude Desktop, Claude Code and Cursor.
- Actions: "Export motion file…", "Process another video".

```
┌──────────────────────────────┬──────────────────────────────┐
│ video + 2D overlay           │ 3D skeleton (orbit, zoom)    │
│                              │                              │
├──────────────────────────────┴──────────────────────────────┤
│ ▶  ───────●────▲──────────▲───────────────  6.40 s / 29.9 s │
│ joints: [R elbow ✓] [R wrist] …     agent connected          │
└─────────────────────────────────────────────────────────────┘
```

### Design direction

The subject is the motion-capture lab and its oldest ancestor: Marey's chronophotographs, which recorded a moving body as a stroboscopic trail of lines. The app borrows that vernacular instead of a generic dashboard.

- **Palette** (each colour carries meaning):
  - Plate graphite `#3A3F44`: window background, deliberately mid-dark rather than black.
  - Gelatin silver `#C9CCC6`: secondary text and rules.
  - Fixer white `#F2F3EE`: primary text, head and torso.
  - Left limbs in signal orange `#E0703A`, right limbs in marker cyan `#3FB6C8`. These are used identically in the overlay, the 3D view and the joint panel, and the pair stays distinguishable for common colour-vision deficiencies.
  - Index yellow `#E8C547` is reserved for agent-cited moments.
- **Type:** one family, Schibsted Grotesk, bundled locally for offline use. Tabular figures for every number (times, positions, counts). Sentence case throughout: no all-caps labels and no monospace readouts.
- **Layout:** intake is a single quiet plate. Evaluation gives the two panes equal weight above a full-width timeline. Panes are separated by space and one rule, not boxed in cards. Content is left-aligned.
- **Signature moment:** on the processing screen, each `preview` from the engine is drawn as a faint stick figure that stays on screen, building a chronophotograph of the athlete's movement as the 2D stage advances. It is the only decorative motion in the app. Everywhere else motion answers an action (seeking, selecting, an agent jump), and reduced-motion settings replace the trail with the static stage list.
- **Copy:** buttons say what they do ("Upload video", "Process video", "Cancel", "Export motion file…"). No slogans. Errors state what happened and the fix, without apologising.

Design review before building: this avoids the common generated looks (cream with serif, near-black with one acid accent, card grids, caps eyebrows, monospace labels). The boldness is spent on the processing screen; everything else stays disciplined.

**Check:** screenshots of all four screens reviewed against this section; keyboard focus visible; full flow on IMG_6066 and one new clip; overlay on the person and 3D pose matching at the start, a fast movement and the end; cancel and each engine error path exercised.

## Phase 4 — MCP server and app bridge

`motion mcp [--library DIR]` is a stdio server, read-only, limited to the app's motion library by default.

| Tool | Returns |
| --- | --- |
| `list_motions()` | Processed clips, with duration and frame count |
| `describe_motion(clip)` | Clip, coordinates, joints, edges and limits: everything except the arrays |
| `get_positions(clip, joints?, start_s?, end_s?, every?)` | A plain table: one row per frame, `t` then `x y z` per requested joint, in metres to 4 decimals. Unavailable values are blank. |
| `show_moment(clip, t, joints?, note?)` | Opens that clip's evaluation screen, seeks to `t`, highlights the joints and adds a timeline marker with the note. Returns the snapped frame time. |

- **Bridge:** the running app listens on a localhost port and writes the port and a random token to a file in its app-data folder. The MCP server reads that file and sends `show_moment` with the token. If the app isn't running, the tool says so and the agent can still answer from data.
- Large requests return the first rows plus a note to narrow the interval or use `every`, rather than flooding the agent's context. Set the row cap from walkthrough testing.
- Server instructions and an `agent-guide` resource carry the field meanings and limits.

**Check:** MCP Inspector exercises each tool. Unit tests cover slicing, nulls, path confinement, the size cap and bridge token rejection. A real agent's `show_moment` call moves the app and leaves a marker.

## Phase 5 — Agent walkthrough and demo recording

1. Record two clips yourself, with different movements, single person, framed full-body, in an accepted format.
2. Process each in the app. Connect two MCP hosts (for example Claude Desktop and Claude Code).
3. For each clip, ask a numerical question, a follow-up, and a question the file cannot answer (jump height, foot loading).
4. Note which tools each agent called, where it went wrong, and whether the timeline markers made answers easy to check. Feed problems back into the tool output and agent guide.
5. Watch one known risk: computing angles over hundreds of frames without code execution. If agents get it wrong, revisit the output layout or the agent guide first; adding derived measures would be a separate decision.
6. Screen-record the best session as the demo. Recordings stay local.

## Phase 6 — Release preparation

- **Curate the commit.** Many experiment folders are untracked today. Decide what belongs in the public history, and confirm `.gitignore` covers motion files, the app's build output (`app/src-tauri/target`, `node_modules`), demo recordings and uppercase `*.MOV`.
- **LICENSE** for the project's own code: Apache-2.0 (chosen 2026-12-03, added).
- **README update:**
  - What the app does, with screenshots from your own footage.
  - Build prerequisites (Rust, Node, `uv`), building the app, and first-run setup.
  - Accepted video formats.
  - MCP setup for common agents.
  - **Getting a checkpoint:** weights are not distributed. Obtain AthletePose3D from its official release under its non-commercial research terms, then run the documented preparation and training (E02 recipe).
  - Limits: hip-relative positions, single person, 0.1 mm is resolution not accuracy, unvalidated on new movements, not for clinical or injury assessment.
- **Citation:** `CITATION.cff` for this project, plus the AthletePose3D BibTeX required when reporting results.
- **Third-party notices:** RT-DETR and ViTPose (Apache-2.0, pinned revisions) with their training datasets credited as listed on their model cards; Schibsted Grotesk (SIL Open Font License); three.js (MIT).
- **Check what is public.** Confirm the W&B project linked from the README shows no AthletePose3D frames or videos, only charts and metrics. Confirm the repo contains no dataset files, label excerpts or copied reference files.
- **Clean-machine test:** follow the README from scratch on another Mac, supplying the checkpoint by hand. Then tag `v0.1.0`. The release carries source only; signed or notarised app builds are a later decision.

## Out of scope for this plan

Live inference (P15), world or gravity-aligned coordinates, multiple people, a filtered or smoothed output, derived measures such as angles, Windows/Linux builds, and any model change.
