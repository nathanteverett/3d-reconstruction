#!/bin/sh
# Install the Motion Study engine into .venv, then run setup (which asks before
# downloading the 2D pose models). Safe to run again. Extra arguments go to
# `motion setup`, e.g. ./install.sh --yes  or  ./install.sh --model my_lifter:create
set -e
cd "$(dirname "$0")"

new_enough() { "$1" -c 'import sys; sys.exit(sys.version_info < (3, 12))' 2>/dev/null; }

if [ ! -x .venv/bin/python ]; then
  PICK=""
  for candidate in ${PYTHON:-} python3.13 python3.12 python3; do
    if command -v "$candidate" >/dev/null 2>&1 && new_enough "$candidate"; then PICK="$candidate"; break; fi
  done
  if [ -z "$PICK" ]; then
    echo "Motion Study needs Python 3.12 or newer. Install it (e.g. brew install python@3.12),"
    echo "or point to one: PYTHON=/path/to/python3.12 ./install.sh"
    exit 1
  fi
  echo "Creating .venv with $PICK"
  "$PICK" -m venv .venv
elif ! new_enough .venv/bin/python; then
  echo ".venv uses a Python older than 3.12. Remove the .venv folder and run ./install.sh again."
  exit 1
fi

echo "Installing the engine (the first run downloads PyTorch and takes a few minutes)"
.venv/bin/python -m pip install --quiet --upgrade pip
.venv/bin/python -m pip install --quiet -e .

exec .venv/bin/python -m motion_tool setup "$@"
