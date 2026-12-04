# Demo, distribution, and agent roadmap

Install a tool from GitHub. Run a movement video locally. Open the resulting `motion.json` in an agent of your choice. Ask a question. Use the timestamps to check the answer against the clip.

**Available today, 2026-12-03.** The Motion Study desktop app, `motion` CLI and MCP server run locally, as described in the [README](README.md#motion-study-app). No 3D model is connected yet: the app ships an empty plug-in point for the model still in development. The GitHub release is planned. Research results and accuracy claims belong in the [model performance roadmap](ROADMAP.md).

## Decisions, 2026-12-03

The [build plan](DEMO_BUILD_PLAN.md) supersedes the first-pass proposals below wherever they differ.

- **Agent:** the user's choice, connected through a local MCP server. The tool ships no chat model.
- **Interface:** MCP tools plus a short agent guide. The motion file stays usable on its own.
- **Output:** joint positions over time, presented plainly. No quality metrics or 2D confidence for agents, and no derived angles in v1.
- **Answer checking:** no pass/fail rubric. Walkthroughs record what agents did.
- **Viewer:** video with 2D overlay beside a rotatable 3D skeleton. The agent's answers move it to the cited moment.
- **Weights:** the trained checkpoint is not distributed, and the release is code-only. Frontend weights come from their original sources.
- **Footage:** recorded for the demo, not distributed.
- **Model plug-in point:** the app runs with no 3D model until one is plugged in through a small adapter (`src/motion_tool/lifting.py`). The 2D frontend still runs, so the overlay and agent tools work on 2D joints in the meantime.
- **Upload screen:** a single "Upload video" button with the accepted formats beneath it, with no headline or tagline.

## Release follow-up — planned, 2026-12-03

The user requested these two deliverables. They are planned work, not completed tasks or new numbered research experiments. They extend the app build plan's demo and release phases.

- [ ] **Clean the repository for distribution with the app.** Organize app/runtime code and research records, remove obsolete scratch material from the release contents while preserving experiment provenance, and update installation, local-checkpoint setup, app/MCP usage, dependencies and third-party notices. Keep the agreed code-only release scope: checkpoints, private footage and generated caches stay out of the distribution. Verify the documented app workflow from a fresh checkout without relying on this workspace's paths or caches.
- [ ] **Make a demo video for socials.** Record and edit the actual app workflow: import a movement clip, show synchronized video/2D overlay and the rotatable 3D reconstruction, then show an agent answer taking the viewer to a cited moment. Add readable captions and identify any sped-up processing. Record the app/model version used; frame unlabeled footage as a workflow demonstration. Keep source footage separate from the release and prepare the edited video for review.

**Progress, 2026-12-03:** the README now covers app installation, local checkpoint setup, app and MCP usage, and dependencies. `THIRD_PARTY_NOTICES.md` and `CITATION.cff` are added, and `.gitignore` covers motion files and demo footage. The code is licensed under Apache-2.0. Still to do for the first item: organize and prune the release contents, and verify setup from a fresh checkout.

**Still open:** social platform, video length, aspect ratio, selected movement and final caption. Choose these when preparing the video. Completion evidence is a reproducible app setup from the cleaned repo and a finished, reviewed social-demo export.

## First design pass

**Proposed first walkthrough.** Run one command with a video path. Get `motion.json`. Ask an agent, “When is my right elbow most bent? Give me the angle and timestamp.” Open the clip at that time. On the existing prototype file, the smallest estimated shoulder–elbow–wrist angle is 23.2° at 6.40 s. This checks the agent’s calculation against the export. Accuracy against the person’s actual pose requires a labeled clip.

| Open decision | Proposed first cut |
| --- | --- |
| Which agent capabilities should the first release support? | Start with file access and numerical computation. The prototype file is 390 KiB for roughly 30 seconds. Try a browser chat with an attachment too. If common prompts fail because the agent cannot compute over the whole file, test a compact summary alongside the full export. |
| Which coordinate conventions should readers implement? | Use seconds and metres in exported files. Declare the position origin separately from axis orientation. Keep each backend’s joint list. Use a null position for an unavailable joint and retain its frame timestamp. Verify with a second skeleton. |
| How should someone inspect an answer? | Return the clip time in seconds. For the first demo, use a synchronized video and skeleton replay. Have the renderer read joints and edges from the export. |
| What can someone install first? | Exercise the current runner on Apple silicon first. It uses MPS, fixed clip paths, and locally cached weights. Confirm a distributable backend and weight setup before picking the default for the public release. |

**Next deliverable.** Use the existing export to test the walkthrough before packaging inference. Check one numerical answer, one follow-up, and one question about a missing measurement. Record which file tools each agent used. Then specify the schema and CLI against the workflow that worked.

## 1. Define the motion file

Use a versioned format that a script, viewer, or agent can read without loading the reconstruction model. A backend adapter translates one model’s native output into this format.

| Include | What the reader needs |
| --- | --- |
| Source and timing | Producer name and version, model or checkpoint identifier when available, frame indices, timestamps in seconds, and how timestamps were obtained. |
| Skeleton | Ordered joint names, anatomical left/right convention, landmark definitions, and connections for drawing. Each export declares its own skeleton. |
| Coordinates | Per-frame 3D positions. Declare units, origin, axis directions, and whether the frame is camera-relative, body-relative, or world-aligned. Identify missing observations explicitly. |
| Optional measurements | Describe available fields, units, and definitions. Distinguish detector scores, tracking gaps, and validated uncertainty. An absent field means the producer did not supply it. |

**Acceptance check.** Read two example exports with different skeletons and coordinate conventions through the same reader. Use a fixture for the second backend until one is integrated. Draw each skeleton from its declared connections. Request a missing joint and get an explicit “unavailable” result.

## 2. Package the local command

- Accept a video path and an output path. Write the motion file. Use one documented default backend for the first install.
- Keep backend dependencies and weight setup with the adapter. Document its tested platforms, supported input, and weight terms.
- Tag a GitHub release. Include install instructions, a shareable example, and a sample question. Use footage cleared for distribution. Verify weight redistribution rights for each backend or document how users obtain the weights themselves.
- Test on a clean machine. A new user should be able to install, run their own clip, and locate the output by following the README.

## 3. Make the demo reproducible

Choose a single-person movement clip. Ask a question in your own words. For example, “When does my left knee bend the most? Show me the frame.” Show the video and skeleton at the timestamp in the answer.

Repeat with a different movement and a question that fits the clip. Use the same command and file format. Record which backend produced each example. An unlabeled clip demonstrates the workflow. Use labeled research results for accuracy claims.

## 4. Try it with two agents

Attach the file or grant a local agent access to it. The user supplies the prompt and uses their existing agent account. Sharing an export with a hosted agent is a separate user action.

- Have two file-capable agents answer the same measurable question from the same export. Check the joint selection, units, and timestamp against a calculation on the file.
- For long clips, have the agent read metadata and compute over the requested joints or interval. Ask a follow-up using the saved file.
- Ask for a measurement the file cannot support. The answer should identify the missing evidence. A skeleton alone does not establish foot loading or injury risk.
- Consider a local Model Context Protocol adapter if opening files becomes a recurring obstacle. Keep the file usable on its own.
