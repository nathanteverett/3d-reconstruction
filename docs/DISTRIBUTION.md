# Distribution guide

The supported install is a Git clone, which includes the compact E11 inference weights and builds the app locally. There are also two optional artifacts: a prebuilt local macOS demo archive with the app and E11 weights, and a code-only source archive. Neither archive contains personal footage, dataset files, processed motion libraries or machine-specific settings. Research plans and results remain in the full checkout.

## Install from a Git clone

On an Apple-silicon Mac with Python 3.12 or newer, Node 22 or newer, Rust and the Xcode command-line tools:

```sh
git clone https://github.com/nathanteverett/3d-reconstruction.git
cd 3d-reconstruction
./install.sh
```

The installer prepares the engine, fetches missing dependencies and 2D model files, selects the tracked E11 weights (`src/motion_tool/weights/e11.pt`, verified by SHA-256), builds the app with `npm ci` and `tauri build`, and opens it. A locally built app is not quarantined, so it needs no Developer ID signing or notarization.

## Install the optional local demo archive

Extract `Motion-Study-0.1.0-macos-arm64-local-demo.zip` into a folder you intend to keep. On an Apple-silicon Mac with Python 3.12 or newer, double-click **Install Motion Study.command**. The installer prepares the engine, fetches missing dependencies and 2D model files, automatically selects E11, and opens Motion Study. It reuses existing packages and model caches. The normal next steps are choosing a video and connecting an agent.

The installer does not install Python or other system tools and does not copy anything into Applications. Everything needed by the engine stays in the extracted folder. After moving that folder, run the installer again to refresh its saved location. The bundled app removes any need for Node or Rust on the recipient's machine.

The package is prepared for local testing. It has not been uploaded or published, and is not a signed/notarized public installer. The new-video and agent-client acceptance check remains the final hands-on review.

## Build the local demo archive

From the full research checkout, using the existing Python environment:

```sh
.venv/bin/python scripts/export_e11_inference.py
cd app
npm ci
npm run check
npm test
npm run tauri build -- --bundles app
cd ..
.venv/bin/python scripts/build_demo_release.py
```

The exporter produces `src/motion_tool/weights/e11.pt` and its identity metadata. It removes training-only state and retains the exact selected E11 tensors. The builder packages those weights with the optimized native app from `app/src-tauri/target/release/bundle/macos` and the engine/app sources. It checks the checkpoint hash and app identity before building the archive. `DEMO_MANIFEST.json` records included paths, sizes, permissions and SHA-256 hashes; the archive also has a checksum sidecar.

The archive excludes research experiments, source training checkpoints, `.venv`, downloaded 2D model caches, personal media, app-library contents and Git history. It contains one explicitly selected compact inference checkpoint. No upload or public release is performed by either script.

To build from a relocated checkout, run the same commands there. Neither installer needs a developer-specific path. To use a different built app location, pass `--app-bundle /path/to/Motion\ Study.app` to the demo builder.

## Build the code-only source archive

```sh
.venv/bin/python scripts/build_source_release.py
```

The result is `dist/motion-study-0.1.0-source.tar.gz`, with a SHA-256 sidecar. It contains app/engine source, dependency lock files, app icons, runtime tests and documentation. It excludes all model weights, including E11. This is for development or source review; it is not the installable demo package.

`SOURCE_MANIFEST.json` records every included source file's hash and size. The builder uses explicit allowed paths and extensions, rejects symlinks, normalizes archive metadata, and verifies the archive against its manifest. Repeated builds from identical source produce identical bytes. The builders read the working tree, so review current edits before sharing an archive.

The research progression is summarized in [docs/RESEARCH.md](RESEARCH.md). The source archive omits training datasets and checkpoints; it does not include the data or full environment required to reproduce training. To create an installable demo from code-only source, the builder also needs the verified compact E11 weights obtained through an appropriate local project copy.

## Python package

```sh
.venv/bin/python -m pip wheel --no-deps --no-build-isolation . --wheel-dir dist
```

The Python wheel contains the engine, reconstruction architecture and any compact E11 weights present when it is built; it does not contain the native app. Building from the code-only source archive produces a wheel without weights. Inspect the wheel contents before sharing it. Installation still requires its declared dependencies and setup.

## Final manual check

Run the new video through the app and try the agent connection from its intended client. Check playback, the raw/smoothed overlay control, `describe_motion`, `get_positions`, and `show_moment`. Select footage intentionally for any public demo; personal clips and screenshots are not automatically included. Keep accuracy claims tied to the validation protocol in [model notes](MODEL.md).
