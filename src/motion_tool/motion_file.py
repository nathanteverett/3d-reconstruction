"""Motion file v0.2: joint positions over time, laid out for agents and viewers.

Layout (see DEMO_BUILD_PLAN.md, Phase 1):
- ``t``: one timestamp per frame, seconds from the first decoded frame.
- ``position[joint]``: one ``[x, y, z]`` per frame in metres (4 decimals = 0.1 mm), or ``null``.
- ``image_2d[joint]``: one ``[u, v]`` per frame in display-oriented pixels (1 decimal), or ``null``.
File axes: x = image right, y = up, z = toward camera, origin = hip midpoint.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SCHEMA = 'motion/0.2'
POSITION_DECIMALS = 4
IMAGE_DECIMALS = 1

COORDS = {
    'units': 'm',
    'decimals': POSITION_DECIMALS,
    'origin': 'hip midpoint (moves with the body)',
    'x': 'image right',
    'y': 'up',
    'z': 'toward camera',
}

BASE_LIMITS = [
    'Positions are relative to the hips: no travel distance, jump height or speed.',
    "No floor or gravity direction: 'up' is the camera's up.",
    'Single person.',
    '0.1 mm is storage resolution, not accuracy.',
]


def native_to_file_axes(xyz: np.ndarray) -> np.ndarray:
    """Model output (x right, y down, z away from camera) -> file axes (x right, y up, z toward camera).

    Flipping both y and z is a 180-degree rotation about x, so handedness is preserved.
    """
    out = np.array(xyz, dtype=np.float64, copy=True)
    out[..., 1] *= -1
    out[..., 2] *= -1
    return out


def _rounded(values: np.ndarray, decimals: int) -> list:
    rows = []
    for row in values:
        if not np.all(np.isfinite(row)):
            rows.append(None)
        else:
            # +0.0 turns -0.0 into 0.0 so the file never shows "-0.0".
            rows.append([round(float(v), decimals) + 0.0 for v in row])
    return rows


def build(*, t, joints, edges, clip: dict, producer: dict, positions=None, image_2d=None,
          head: str = 'ear midpoint', extra_limits=()) -> dict:
    """Assemble a motion document. ``positions`` are already in file axes, shape (T, J, 3) or None."""
    t = np.asarray(t, dtype=np.float64)
    count = len(t)
    doc = {
        'schema': SCHEMA,
        'producer': producer,
        'clip': clip,
        'coords': dict(COORDS),
        'skeleton': {'joints': list(joints), 'head': head, 'edges': [list(e) for e in edges]},
        'limits': list(BASE_LIMITS) + list(extra_limits),
        't': [round(float(v), 6) for v in t],
        'position': {},
        'image_2d': {},
    }
    if positions is None:
        positions = np.full((count, len(joints), 3), np.nan)
    positions = np.asarray(positions, dtype=np.float64)
    if positions.shape != (count, len(joints), 3):
        raise ValueError(f'positions shape {positions.shape} does not match ({count}, {len(joints)}, 3)')
    for j, name in enumerate(joints):
        doc['position'][name] = _rounded(positions[:, j], POSITION_DECIMALS)
    if image_2d is not None:
        image_2d = np.asarray(image_2d, dtype=np.float64)
        if image_2d.shape != (count, len(joints), 2):
            raise ValueError(f'image_2d shape {image_2d.shape} does not match ({count}, {len(joints)}, 2)')
        for j, name in enumerate(joints):
            doc['image_2d'][name] = _rounded(image_2d[:, j], IMAGE_DECIMALS)
    validate(doc)
    return doc


def validate(doc: dict) -> None:
    problems = []
    if doc.get('schema') != SCHEMA:
        problems.append(f"schema is {doc.get('schema')!r}, expected {SCHEMA!r}")
    joints = doc.get('skeleton', {}).get('joints', [])
    if len(set(joints)) != len(joints) or not joints:
        problems.append('skeleton.joints must be a non-empty list of unique names')
    for edge in doc.get('skeleton', {}).get('edges', []):
        if len(edge) != 2 or any(name not in joints for name in edge):
            problems.append(f'edge {edge} names a joint not in skeleton.joints')
    t = doc.get('t', [])
    if any(b <= a for a, b in zip(t, t[1:])):
        problems.append('t must increase strictly')
    for key, width in (('position', 3), ('image_2d', 2)):
        table = doc.get(key, {})
        for name, rows in table.items():
            if name not in joints:
                problems.append(f'{key} has unknown joint {name!r}')
                continue
            if len(rows) != len(t):
                problems.append(f'{key}[{name!r}] has {len(rows)} rows for {len(t)} timestamps')
            for row in rows:
                if row is not None and (len(row) != width or not all(math.isfinite(v) for v in row)):
                    problems.append(f'{key}[{name!r}] has a malformed row {row!r}')
                    break
        if key == 'position' and set(table) != set(joints):
            problems.append('position must list every joint (use null rows when unavailable)')
    if problems:
        raise ValueError('Invalid motion file: ' + '; '.join(problems))


def dumps(doc: dict) -> str:
    """Pretty header, one line per array: readable by people and cheap to scan."""
    def inline(value):
        return json.dumps(value, separators=(',', ':'), allow_nan=False)

    lines = ['{']
    keys = list(doc)
    for i, key in enumerate(keys):
        comma = ',' if i < len(keys) - 1 else ''
        value = doc[key]
        if key in ('position', 'image_2d'):
            if not value:
                lines.append(f'  "{key}": {{}}{comma}')
                continue
            lines.append(f'  "{key}": {{')
            names = list(value)
            for k, name in enumerate(names):
                inner = ',' if k < len(names) - 1 else ''
                lines.append(f'    {json.dumps(name)}: {inline(value[name])}{inner}')
            lines.append(f'  }}{comma}')
        elif key == 't':
            lines.append(f'  "t": {inline(value)}{comma}')
        else:
            block = json.dumps(value, indent=2, allow_nan=False).replace('\n', '\n  ')
            lines.append(f'  {json.dumps(key)}: {block}{comma}')
    lines.append('}')
    return '\n'.join(lines) + '\n'


def write(path: Path, doc: dict) -> None:
    validate(doc)
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(dumps(doc))
    tmp.replace(path)


@dataclass
class Motion:
    doc: dict
    t: np.ndarray
    joints: list[str]
    positions: np.ndarray  # (T, J, 3), NaN where unavailable
    image_2d: np.ndarray | None  # (T, J, 2) or None

    @property
    def has_3d(self) -> bool:
        return bool(np.isfinite(self.positions).any())

    @property
    def has_2d(self) -> bool:
        return self.image_2d is not None and bool(np.isfinite(self.image_2d).any())

    def header(self) -> dict:
        """Everything except the per-frame arrays."""
        head = {k: v for k, v in self.doc.items() if k not in ('t', 'position', 'image_2d')}
        available = np.isfinite(self.positions).all(axis=2)
        head['availability'] = {
            'frames': len(self.t),
            'frames_with_any_3d': int(available.any(axis=1).sum()),
            'per_joint_3d_frames': {name: int(available[:, j].sum()) for j, name in enumerate(self.joints)},
            'image_2d': self.has_2d,
        }
        return head

    def frame_at(self, seconds: float) -> int:
        """Index of the frame whose timestamp is nearest to ``seconds``."""
        i = int(np.searchsorted(self.t, seconds))
        if i <= 0:
            return 0
        if i >= len(self.t):
            return len(self.t) - 1
        return i if abs(self.t[i] - seconds) < abs(self.t[i - 1] - seconds) else i - 1

    def select(self, joints=None, start_s=None, end_s=None, every: int = 1):
        names = list(joints) if joints else list(self.joints)
        unknown = [n for n in names if n not in self.joints]
        if unknown:
            raise KeyError(f"Unknown joint(s): {', '.join(unknown)}. Available: {', '.join(self.joints)}")
        mask = np.ones(len(self.t), dtype=bool)
        if start_s is not None:
            mask &= self.t >= start_s - 1e-9
        if end_s is not None:
            mask &= self.t <= end_s + 1e-9
        frames = np.flatnonzero(mask)[::max(1, int(every))]
        return names, frames


def from_doc(doc: dict) -> Motion:
    validate(doc)
    joints = doc['skeleton']['joints']
    t = np.asarray(doc['t'], dtype=np.float64)

    def stack(table, width):
        out = np.full((len(t), len(joints), width), np.nan)
        for j, name in enumerate(joints):
            for i, row in enumerate(table.get(name, [None] * len(t))):
                if row is not None:
                    out[i, j] = row
        return out

    image = stack(doc['image_2d'], 2) if doc.get('image_2d') else None
    return Motion(doc=doc, t=t, joints=joints, positions=stack(doc['position'], 3), image_2d=image)


def read(path: Path) -> Motion:
    return from_doc(json.loads(Path(path).read_text()))
