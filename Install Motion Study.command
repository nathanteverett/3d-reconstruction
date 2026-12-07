#!/bin/sh
# Double-click from Finder. Keep this file beside install.sh and Motion Study.app.
cd "$(dirname "$0")" || exit 1
if ./install.sh "$@"; then
  exit 0
else
  task_status=$?
  printf '\nInstallation stopped. The message above explains what needs attention.\n'
  if [ -t 0 ]; then
    printf 'Press Return to close this window. '
    read -r task_reply
  fi
  exit "$task_status"
fi
