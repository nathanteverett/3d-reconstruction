# Demo, distribution, and agent roadmap

Install a tool from GitHub. Run a movement video locally. Open the resulting `motion.json` in an agent of your choice. Ask a question. Use the timestamps to check the answer against the clip.

**Current status, 2026-12-07.** Research/model work is complete. E09 finished and verified all result artifacts; E08 epoch 5 remains the final model. The optimized local app/demo package and code-only source archive are built and verified. The user asked to finish the project and explicitly chose to wait for better footage before recording the social demo. No further experiment is queued. [Release checklist](docs/RELEASE.md), [final research review](experiments/E09/REVIEW.md).

## Final handoff checklist

- [x] Select and freeze the final model: E08 epoch 5 after the five-epoch E09 continuation.
- [x] Complete the final frozen E08 test report: 48.49 mm coordinate RMSE on 1,142 eligible clips; six result-artifact files verified. Model selection stays fixed.
- [x] Complete the matched E07/E08 test follow-up with mean error, SD/tails and continuity metrics; retain the validation-selected E08 app model.
- [x] Make E08 automatic in the app, CLI and installer; retain optional display-only 2D smoothing.
- [x] Build the optimized Apple-silicon app and package its verified compact inference weights.
- [x] Produce the allowlisted 93-file demo ZIP (5.63 MB) and 88-file source archive (292 KB), with file manifests and checksums.
- [x] Pass 37 engine/model tests, four overlay tests, four desktop-shell tests and clean Svelte checks.
- [x] Verify actual installation from a relocated extracted package with fresh settings; default E08, environment checks, MCP stdio connection, all four registered tools and the agent guide pass. This reused installed dependencies/model cache and did not change the user's app settings; a fresh-machine installation is still untested.
- [ ] User acceptance: better movement video plus the intended agent client; ideally include another Mac for the install check.
- [ ] Record/edit the social demo after that test. **User explicitly chose to wait for the better video on December 7; do not substitute IMG_6066.**
- [ ] Publish the intended GitHub/app release after review. The local archive is not a signed/notarized public installer and still requires Python 3.12+.

Verified artifacts are in `dist`; detailed evidence is in `dist/local-demo-audit.json`. The existing GitHub repository is private. No public release or footage upload has been made.

## Accepted v1 scope, 2026-12-06

- E08 epoch 5 is the default model. The installable local demo includes compact inference weights; the research checkout can continue loading its original verified checkpoint in place. Personal footage remains excluded. This updates the earlier code-only demo proposal; a separate code-only source archive remains available.
- Smooth the **2D overlay only**, enabled by default with a **Smooth overlay** toggle. Use past and future frames for this offline display. Keep model inputs, reconstructed 3D, exports and agent measurements unchanged.
- The display implementation uses a centered median (±0.067 s) followed by a Gaussian average (sigma 0.06 s, support ±0.15 s). Missing joints remain missing; disconnected detection segments are not blended. These are presentation defaults, not a new research experiment or an accuracy claim.
- Clean source distribution and documentation while preserving research provenance locally. The user explicitly requested a sub-agent for this work.
- User review: a better movement video and an agent-guided timestamp check. Then prepare the final demo/social export. The 54-frame and deeper-network ideas remain optional research proposals, with no new run authorized.

**Install-only onboarding — accepted December 6:** the user confirmed smoothing works and requested E08 as the default, with video selection and agent connection as the only normal user inputs after installation. Default model selection now applies to the app, CLI and setup. The installer resolves bundled E08 automatically, validates its identity, prepares missing frontend dependencies and opens the app; model paths and architecture choices are developer overrides only. Existing local weights/cache are reused. A missing/corrupt default model stops setup rather than silently delivering 2D-only output.

The compact export contains exactly the trained model tensors and minimal inference metadata (3,245,499 bytes, SHA-256 `c8db41faf9a572551514c0eabc5d2fa37f150785cf4baabe6229fc072bad409b`), with no optimizer state, dataset metadata or footage. Output parity with the original E08 checkpoint is exact. A relocated-folder setup test with no saved settings or research files selected this model automatically and passed doctor checks, using the Mac's installed dependencies and existing 2D cache. This is not a cold-network or fresh-machine installation test. The local macOS demo package includes the prebuilt Apple-silicon app; Python 3.12+ is still a prerequisite. Nothing has been published.

## Decisions, 2026-12-03

The [build plan](DEMO_BUILD_PLAN.md) supersedes the first-pass proposals below wherever they differ.

- **Agent:** the user's choice, connected through a local MCP server. The tool ships no chat model.
- **Interface:** MCP tools plus a short agent guide. The motion file stays usable on its own.
- **Output:** joint positions over time, presented plainly. No quality metrics or 2D confidence for agents, and no derived angles in v1.
- **Answer checking:** no pass/fail rubric. Walkthroughs record what agents did.
- **Viewer:** video with 2D overlay beside a rotatable 3D skeleton. The agent's answers move it to the cited moment.
- **Weights (historical):** the initial proposal was code-only. The December 6 install-only demo now includes compact E08 inference weights locally; public publication remains pending. Frontend weights come from their original sources.
- **Footage:** recorded for the demo, not distributed.
- **Model plug-in point:** E08 is the default through `motion_tool.e08:create`. An explicit developer override can select another adapter or 2D-only mode; normal app users do not make this choice.
- **Upload screen:** a single "Upload video" button with the accepted formats beneath it, with no headline or tagline.

## Historical release follow-up — planned, 2026-12-03

The user requested these two deliverables. They are planned work, not completed tasks or new numbered research experiments. They extend the app build plan's demo and release phases.

**Progress, 2026-12-06:** E08 is connected through the packaged adapter, with its local checkpoint path saved in app settings. The native app was rebuilt; the default-on **Smooth overlay** control and raw comparison were verified. Four display tests, 31 Python runtime/model tests, three desktop-shell tests and the Svelte checks passed. A real local MCP stdio client successfully called all four tools and moved the open app to the E08 clip. This verifies transport and tool behavior, while the user's chosen-agent walkthrough remains pending.

The cleanup sub-agent refreshed the README, model notes and release instructions, and prepared an allowlisted **84-file source archive (~284 KB)** with verified file hashes. Its extracted runtime tests passed with expected skips for undistributed weights/footage; wheel and source-package contents were audited. No research data was deleted or uploaded. The remaining acceptance work is a new user video plus their intended agent client, followed by selecting/recording the final social demo. See [distribution instructions](docs/DISTRIBUTION.md).

- [ ] **Complete distribution acceptance.** Source cleanup, package allowlists and installation/model documentation are prepared. The local demo includes compact E08 weights and the native app; the separate source archive excludes weights. Private footage, training checkpoints and caches stay excluded. Still verify the full app/video/agent workflow on a fresh machine, then complete the intended public release review.
- [ ] **Make a demo video for socials.** Record and edit the actual app workflow: import a movement clip, show synchronized video/2D overlay and the rotatable 3D reconstruction, then show an agent answer taking the viewer to a cited moment. Add readable captions and identify any sped-up processing. Record the app/model version used; frame unlabeled footage as a workflow demonstration. Keep source footage separate from the release and prepare the edited video for review.

**Progress, 2026-12-03:** the README now covers app installation, local checkpoint setup, app and MCP usage, and dependencies. `THIRD_PARTY_NOTICES.md` and `CITATION.cff` are added, and `.gitignore` covers motion files and demo footage. The code is licensed under Apache-2.0. Still to do for the first item: organize and prune the release contents, and verify setup from a fresh checkout.

**Still open:** social platform, video length, aspect ratio, selected movement and final caption. Choose these when preparing the video. Completion evidence is a reproducible app setup from the cleaned repo and a finished, reviewed social-demo export.

## Historical first design pass

These notes record early proposals. The final checklist and accepted v1 scope above supersede them; they are not additional requirements for closing this project.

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
