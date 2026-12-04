"""The E02 full-data baseline as a Motion Study 3D model, loaded from its local checkpoint.

The checkpoint is not distributed. By default this reads the verified E02 run in this
checkout (experiments/E02/runs/ba9b8d61/best.pt) in place; MOTION_STUDY_CHECKPOINT points
at another checkpoint of the same architecture (E04, for example), which skips the E02
identity check but still checks the model source. Connect it with:

    motion setup --model motion_tool.e02:create

Inference matches experiments/E02/infer_personal.py: every complete 27-frame window of
detected frames is reconstructed, and each frame's position is the mean over the windows
that cover it. Frames that no complete window covers are left unavailable (NaN).
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
DEFAULT_CHECKPOINT = REPO / 'experiments' / 'E02' / 'runs' / 'ba9b8d61' / 'best.pt'
E02_CHECKPOINT_SHA256 = '9db328266bac208704e9619e781f9a087ef5265016761a1188b7b5f030dc5070'
MODEL_SOURCE = 'src/reconstruction/model.py'
BATCH = 32


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


class E02Lifter:
    name = 'e02-baseline'
    is_reconstruction = True

    def __init__(self, checkpoint: str | os.PathLike | None = None, device: str | None = None):
        import torch

        from motion_tool.frontend import pick_device
        from reconstruction.model import Reconstructor

        override = checkpoint or os.environ.get('MOTION_STUDY_CHECKPOINT')
        self.checkpoint = Path(override).expanduser() if override else DEFAULT_CHECKPOINT
        if not self.checkpoint.is_file():
            raise FileNotFoundError(f'3D model checkpoint not found: {self.checkpoint}')
        self.checkpoint_sha256 = _sha256(self.checkpoint)
        if not override and self.checkpoint_sha256 != E02_CHECKPOINT_SHA256:
            raise ValueError(f'{self.checkpoint} is not the verified E02 checkpoint (SHA-256 differs)')

        saved = torch.load(self.checkpoint, map_location='cpu', weights_only=False)
        recorded = saved.get('provenance', {}).get('source_sha256', {}).get(MODEL_SOURCE)
        if recorded and _sha256(REPO / MODEL_SOURCE) != recorded:
            raise ValueError(f'{MODEL_SOURCE} changed since this checkpoint was trained')
        config = saved['config']
        self.context = int(config['context'])
        self.model = Reconstructor(**{k: config[k] for k in
                                      ['context', 'joints', 'width', 'heads', 'blocks', 'ffn_expansion']})
        self.model.load_state_dict(saved['model'], strict=True)
        self.device = device or pick_device(os.environ.get('MOTION_STUDY_DEVICE', 'auto'))
        self.model = self.model.eval().requires_grad_(False).to(self.device)
        self.run_id = self.checkpoint.parent.name
        self.label = ('E02 full-data baseline' if not override else 'Reconstructor') + f' (run {self.run_id})'

    def describe(self) -> dict:
        return {'checkpoint': str(self.checkpoint), 'checkpoint_sha256': self.checkpoint_sha256,
                'run_id': self.run_id, 'context_frames': self.context,
                'aggregation': 'mean over overlapping complete windows', 'device': self.device}

    def lift(self, data, progress=None) -> np.ndarray:
        import torch

        x = np.asarray(data.inputs, dtype=np.float32)
        context = self.context
        valid = np.isfinite(x).all(axis=(1, 2))
        starts = [i for i in range(len(x) - context + 1) if valid[i:i + context].all()]
        total = np.zeros(x.shape, dtype=np.float64)
        coverage = np.zeros(len(x), dtype=np.int64)
        with torch.inference_mode():
            for offset in range(0, len(starts), BATCH):
                selected = starts[offset:offset + BATCH]
                batch = torch.from_numpy(np.stack([x[s:s + context] for s in selected])).to(self.device)
                predictions = self.model(batch).cpu().numpy().astype(np.float64)
                if not np.isfinite(predictions).all():
                    raise ValueError('The 3D model produced non-finite positions')
                for start, prediction in zip(selected, predictions):
                    total[start:start + context] += prediction
                    coverage[start:start + context] += 1
                if progress:
                    progress(min(1.0, (offset + len(selected)) / len(starts)))
        positions = total / np.maximum(coverage, 1)[:, None, None]
        positions[coverage == 0] = np.nan
        return positions


def create():
    return E02Lifter()
