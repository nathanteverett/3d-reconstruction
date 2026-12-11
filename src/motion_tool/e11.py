"""Motion Study's default E11 model, included in the installable demo package.

Loads the verified 87-frame epoch-5 checkpoint in place; the packaged architecture is
an exact copy of the frozen training source. The shared complete-window inference
keeps E11's uniform overlap averaging. Display smoothing never enters this adapter.
"""
from __future__ import annotations

import os
from pathlib import Path

from motion_tool.e02 import E02Lifter, _sha256
from motion_tool.paths import DEFAULT_MODEL, read_settings

DEFAULT_CHECKPOINT = Path(__file__).resolve().parents[2] / 'experiments/E11/runs/6a2c7828/best.pt'
CHECKPOINT_SHA256 = '7677b1ee73f0622560832aa0b5ad5e0ab48e3861bf3a02f717ad8a3afd0c39b9'
BUNDLED_CHECKPOINT = Path(__file__).resolve().parent / 'weights' / 'e11.pt'
INFERENCE_SHA256 = 'e3f41e16284f212d77b5e0de13384966128377bf36645d848ca83c89da9e429e'


def resolve_checkpoint(checkpoint=None, *, settings=None) -> Path:
    """Explicit override, saved E11 path, packaged weights, then research checkout."""
    override = checkpoint or os.environ.get('MOTION_STUDY_CHECKPOINT')
    if override:
        return Path(override).expanduser()
    settings = read_settings() if settings is None else settings
    saved = settings.get('checkpoint')
    if settings.get('lifter') in (DEFAULT_MODEL, 'e11_adapter:create') and saved:
        path = Path(saved).expanduser()
        if path.is_file():
            return path
    for path in (BUNDLED_CHECKPOINT, DEFAULT_CHECKPOINT):
        if path.is_file():
            return path
    raise FileNotFoundError('The E11 model is missing from this installation. '
                            'Run the installer from the complete Motion Study demo package again.')


def verify_checkpoint(checkpoint: Path) -> str:
    if not checkpoint.is_file():
        raise FileNotFoundError(f'The configured E11 model is missing: {checkpoint}')
    digest = _sha256(checkpoint)
    if digest not in (CHECKPOINT_SHA256, INFERENCE_SHA256):
        raise ValueError('This is not the verified E11 epoch-5 checkpoint (SHA-256 differs)')
    return digest


class E11Lifter(E02Lifter):
    name = 'e11-context87'
    is_reconstruction = True

    def __init__(self, checkpoint: str | os.PathLike | None = None, device: str | None = None):
        self.checkpoint = resolve_checkpoint(checkpoint)
        # Verify identity before unpickling, including when an external path was supplied.
        self.checkpoint_sha256 = verify_checkpoint(self.checkpoint)

        import torch
        from reconstruction import alternating, model
        from motion_tool.frontend import pick_device

        saved = torch.load(self.checkpoint, map_location='cpu',
                           weights_only=True)
        hashes = saved['provenance']['source_sha256']
        for key, module in [('experiments/E11/frozen/alternating_model.py', alternating), ('src/reconstruction/model.py', model)]:
            if _sha256(Path(module.__file__)) != hashes[key]:
                raise ValueError(f'Packaged E11 architecture differs from the trained source: {key}')
        config = saved['config']
        if config['context'] != 87 or config['attention'] != 'factorized_alternating':
            raise ValueError('Expected E11 with 87-frame alternating attention')
        self.model = alternating.AlternatingReconstructor(**{k: config[k] for k in
            ['context', 'joints', 'width', 'heads', 'blocks', 'ffn_expansion']})
        self.model.load_state_dict(saved['model'], strict=True)
        self.context = int(config['context'])
        self.device = device or pick_device(os.environ.get('MOTION_STUDY_DEVICE', 'auto'))
        self.model = self.model.eval().requires_grad_(False).to(self.device)
        self.run_id = '6a2c7828'
        self.epoch = int(saved['state']['best_epoch'])
        self.label = f'E11 · 87-frame alternating attention · epoch {self.epoch}'

    def describe(self):
        return {**super().describe(), 'experiment': 'E11', 'epoch': self.epoch,
                'training_checkpoint_sha256': CHECKPOINT_SHA256,
                'attention': 'S-T-S-T', 'postprocessing': 'none beyond overlap averaging'}


def create():
    return E11Lifter()
