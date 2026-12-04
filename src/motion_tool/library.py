"""The motion library: one folder per processed clip, shared by the app, CLI and MCP server.

library/<clip_id>/
    clip.json      summary for lists (title, duration, model, source path)
    motion.json    the motion file (schema motion/0.2)
    frontend.npz   cached 2D detections, so re-running a model skips the slow stage
    thumb.jpg      first-frame thumbnail
    moments.json   moments an agent pointed at (written by the app)
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from motion_tool import motion_file
from motion_tool.paths import library_dir


def file_sha256(path, chunk: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        while block := handle.read(chunk):
            digest.update(block)
    return digest.hexdigest()


def clip_dir(clip_id: str, root=None) -> Path:
    return library_dir(root) / clip_id


def list_clips(root=None) -> list[dict]:
    base = library_dir(root)
    clips = []
    if not base.exists():
        return clips
    for folder in base.iterdir():
        summary = folder / 'clip.json'
        if folder.is_dir() and summary.exists() and (folder / 'motion.json').exists():
            try:
                clips.append(json.loads(summary.read_text()))
            except json.JSONDecodeError:
                continue
    return sorted(clips, key=lambda c: c.get('created', ''), reverse=True)


def resolve(ref: str, root=None) -> dict:
    """Find a clip by id, id prefix, title or source file name (case-insensitive)."""
    clips = list_clips(root)
    ref_l = ref.strip().lower()
    for test in (lambda c: c['id'] == ref,
                 lambda c: c['id'].startswith(ref_l) and len(ref_l) >= 4,
                 lambda c: c.get('title', '').lower() == ref_l,
                 lambda c: c.get('source_name', '').lower() == ref_l):
        matches = [c for c in clips if test(c)]
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            raise LookupError(f"{ref!r} matches {len(matches)} clips; use the clip id instead: "
                              + ', '.join(c['id'] for c in matches))
    names = ', '.join(f"{c['title']} ({c['id']})" for c in clips) or 'none yet'
    raise LookupError(f'No clip called {ref!r}. Available: {names}')


def load_motion(clip_id: str, root=None) -> motion_file.Motion:
    return motion_file.read(clip_dir(clip_id, root) / 'motion.json')
