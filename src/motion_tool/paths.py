"""Where the app and engine keep their shared state.

The Tauri app and this package must agree on these locations. Both honour
MOTION_STUDY_HOME so tests and development runs can use a scratch folder.
"""
import json
import os
import sys
from pathlib import Path

APP_ID = 'dev.motionstudy.app'
DEFAULT_MODEL = 'motion_tool.e08:create'


def app_home() -> Path:
    override = os.environ.get('MOTION_STUDY_HOME')
    if override:
        return Path(override).expanduser()
    if sys.platform == 'darwin':
        return Path.home() / 'Library' / 'Application Support' / APP_ID
    base = os.environ.get('XDG_DATA_HOME') or str(Path.home() / '.local' / 'share')
    return Path(base) / APP_ID


def library_dir(root: Path | None = None) -> Path:
    return Path(root) if root else app_home() / 'library'


def bridge_file() -> Path:
    return app_home() / 'bridge.json'


def read_settings() -> dict:
    try:
        settings = json.loads((app_home() / 'settings.json').read_text())
        return settings if isinstance(settings, dict) else {}
    except (OSError, ValueError):
        return {}
