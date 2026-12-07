#!/bin/sh
# Install the local engine, select E08 automatically, and open Motion Study.
# The bundled demo needs Python 3.12+; a source checkout also needs Node and Rust.
set -eu
cd "$(dirname "$0")"
task_install_root=$(pwd -P)

if [ "$(uname -s)" != Darwin ]; then
  echo "This Motion Study demo is for macOS. Other platforms have not been validated."
  exit 1
fi

# Finder does not always inherit the terminal's Homebrew/Cargo search paths.
PATH="/opt/homebrew/bin:/usr/local/bin:$HOME/.cargo/bin:$PATH"
export PATH
new_enough() { "$1" -c 'import sys; sys.exit(sys.version_info < (3, 12))' 2>/dev/null; }

task_bundle="$task_install_root/Motion Study.app"
if [ ! -x "$task_bundle/Contents/MacOS/motion-study" ]; then
  if [ ! -f app/package-lock.json ] || ! command -v npm >/dev/null 2>&1 || ! command -v cargo >/dev/null 2>&1; then
    echo "This source checkout needs Node 22 and Rust to build the app."
    echo "Use the local demo archive with Motion Study.app for installation without those build tools."
    exit 1
  fi
  task_bundle=""
fi

if [ ! -x .venv/bin/python ]; then
  task_python=""
  task_python_override="${MOTION_STUDY_INSTALL_PYTHON:-${PYTHON:-}}"
  if [ -n "$task_python_override" ]; then
    if command -v "$task_python_override" >/dev/null 2>&1 && new_enough "$task_python_override"; then
      task_python="$task_python_override"
    else
      echo "The selected Python is unavailable or older than 3.12: $task_python_override"
      exit 1
    fi
  else
    for task_candidate in python3.13 python3.12 python3; do
      if command -v "$task_candidate" >/dev/null 2>&1 && new_enough "$task_candidate"; then
        task_python="$task_candidate"
        break
      fi
    done
  fi
  if [ -z "$task_python" ]; then
    echo "Motion Study needs Python 3.12 or newer. Install it, then run this installer again."
    echo "No system software has been installed or changed."
    exit 1
  fi
  echo "Preparing Motion Study's Python environment..."
  "$task_python" -m venv .venv
elif ! new_enough .venv/bin/python; then
  echo "This folder's .venv uses Python older than 3.12. Rename it, then run the installer again."
  exit 1
fi

echo "Installing Motion Study. The first install downloads its Python dependencies and 2D models."
echo "Existing packages and cached model files are reused."
.venv/bin/python -m pip install --quiet -e .
.venv/bin/python -m motion_tool setup --yes "$@"

if [ -z "$task_bundle" ]; then
  echo "Building the local desktop app..."
  (
    cd app
    npm ci
    npm run tauri build -- --bundles app
  )
  task_bundle="$task_install_root/app/src-tauri/target/release/bundle/macos/Motion Study.app"
fi

if [ ! -x "$task_bundle/Contents/MacOS/motion-study" ]; then
  echo "The app bundle was not produced. The Python engine is installed; check the build output above."
  exit 1
fi

echo "Motion Study is ready. Choose a video and connect your agent in the app."
if [ "${MOTION_STUDY_NO_LAUNCH:-0}" != 1 ]; then
  open "$task_bundle"
fi
