"""The model seam: where a 2D-to-3D reconstruction model plugs in.

E08 is the default model for the app and CLI. Custom adapters and the explicit ``none``
2D-only developer mode remain available through command-line overrides:

    # my_lifter.py
    import numpy as np
    from motion_tool.lifting import LiftInput

    class MyLifter:
        name = 'my-model'
        label = 'My reconstruction model v3'
        is_reconstruction = True

        def __init__(self):
            ...  # load weights here (path from an environment variable, for example)

        def describe(self) -> dict:
            return {'checkpoint_sha256': '...', 'context_frames': 27}

        def lift(self, data: LiftInput, progress=None) -> np.ndarray:
            # data.inputs: (T, 13, 3) normalised x, y and raw 2D score (E02 input contract)
            # return: (T, 13, 3) metres, hip-midpoint-relative, camera axes
            #         x right, y down, z away from camera; NaN where unavailable.
            ...

    def create():
        return MyLifter()

Then select it with ``--lifter my_lifter:create`` (module importable on PYTHONPATH),
``MOTION_STUDY_LIFTER=my_lifter:create``, or for the app ``motion setup --model my_lifter:create``.
motion_tool/e02.py is a working example: the local E02 checkpoint.
"""
from __future__ import annotations

import importlib
import os
from dataclasses import dataclass, field
from typing import Callable, Protocol, runtime_checkable

import numpy as np

from motion_tool.skeleton import JOINTS
from motion_tool.paths import DEFAULT_MODEL, read_settings


@dataclass
class LiftInput:
    inputs: np.ndarray  # (T, J, 3): x, y normalised by image width ([-1, 1] across), raw 2D score
    xy: np.ndarray  # (T, J, 2) display-oriented pixels; NaN where no person was found
    scores: np.ndarray  # (T, J) raw frontend scores (not probabilities)
    timestamps: np.ndarray  # (T,) seconds
    fps: float
    image_size: tuple[int, int]  # (width, height)
    joints: list[str] = field(default_factory=lambda: list(JOINTS))


@runtime_checkable
class Lifter(Protocol):
    name: str
    label: str
    is_reconstruction: bool

    def describe(self) -> dict: ...

    def lift(self, data: LiftInput, progress: Callable[[float], None] | None = None) -> np.ndarray | None: ...


class NoLifter:
    """The empty seam: no 3D model connected. Produces no positions."""
    name = 'none'
    label = 'No 3D model connected'
    is_reconstruction = False

    def describe(self) -> dict:
        return {}

    def lift(self, data, progress=None):
        return None


class FlatDebugLifter:
    """Development aid for the 3D view only: 2D joints placed on a flat plane at z = 0.

    Scaled so the median head-to-ankle pixel height is 1.6 m. This is not a reconstruction,
    and files it writes say so in their limits.
    """
    name = 'debug-flat'
    label = 'Debug: 2D joints on a flat plane (not a reconstruction)'
    is_reconstruction = False

    def describe(self) -> dict:
        return {'scale': 'median head-to-ankle pixel height mapped to 1.6 m'}

    def lift(self, data, progress=None):
        xy = np.asarray(data.xy, dtype=np.float64)
        hips = xy[:, [JOINTS.index('left_hip'), JOINTS.index('right_hip')]].mean(axis=1, keepdims=True)
        ankles = xy[:, [JOINTS.index('left_ankle'), JOINTS.index('right_ankle')]].mean(axis=1)
        height = np.linalg.norm(xy[:, JOINTS.index('head')] - ankles, axis=1)
        median = np.nanmedian(height) if np.isfinite(height).any() else np.nan
        scale = 1.6 / median if np.isfinite(median) and median > 0 else 1.0 / max(data.image_size)
        relative = (xy - hips) * scale
        return np.concatenate([relative, np.zeros(relative.shape[:-1] + (1,))], axis=-1)


BUILTIN = {'none': NoLifter, 'debug-flat': FlatDebugLifter}


def load_lifter(spec: str | None = None) -> Lifter:
    """``none`` | ``debug-flat`` | ``package.module:factory`` (factory returns a Lifter)."""
    settings = read_settings()
    spec = (spec or os.environ.get('MOTION_STUDY_LIFTER') or settings.get('lifter') or DEFAULT_MODEL).strip()
    if spec in BUILTIN:
        return BUILTIN[spec]()
    if ':' not in spec:
        raise ValueError(f"Unknown model {spec!r}. Use 'none', 'debug-flat' or 'module:factory'.")
    module_name, attr = spec.split(':', 1)
    factory = getattr(importlib.import_module(module_name), attr)
    lifter = factory()
    missing = [a for a in ('name', 'label', 'is_reconstruction', 'describe', 'lift') if not hasattr(lifter, a)]
    if missing:
        raise TypeError(f"{spec} returned an object without {', '.join(missing)}; see motion_tool.lifting")
    return lifter


def run_lifter(lifter: Lifter, data: LiftInput, progress=None) -> np.ndarray | None:
    """Call the lifter and check its output contract."""
    out = lifter.lift(data, progress)
    if out is None:
        return None
    out = np.asarray(out, dtype=np.float64)
    expected = (len(data.timestamps), len(data.joints), 3)
    if out.shape != expected:
        raise ValueError(f'Model {lifter.name!r} returned shape {out.shape}; expected {expected}')
    if np.isinf(out).any():
        raise ValueError(f'Model {lifter.name!r} returned infinite values; use NaN for unavailable')
    return out
