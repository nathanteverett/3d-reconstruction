"""Motion Study's default E08 model, included in the installable demo package.

Loads the verified 87-frame epoch-5 checkpoint in place; the packaged architecture is
an exact copy of the frozen training source. The shared complete-window inference
keeps E08's uniform overlap averaging. Display smoothing never enters this adapter.
"""
from __future__ import annotations

import os
from pathlib import Path

from motion_tool.e02 import E02Lifter, _sha256
from motion_tool.paths import DEFAULT_MODEL, read_settings

DEFAULT_CHECKPOINT = Path(__file__).resolve().parents[2] / 'experiments/E08/runs/5d16a15b/best.pt'
CHECKPOINT_SHA256 = 'f195ed820e7818d6f0f485b0b49538d2c25bc7e5a463ebbfbcf7f86b22573e2d'
BUNDLED_CHECKPOINT = Path(__file__).resolve().parent / 'weights' / 'e08.pt'
INFERENCE_SHA256 = 'c8db41faf9a572551514c0eabc5d2fa37f150785cf4baabe6229fc072bad409b'


def resolve_checkpoint(checkpoint=None, *, settings=None) -> Path:
    """Explicit override, saved E08 path, packaged weights, then research checkout."""
    override = checkpoint or os.environ.get('MOTION_STUDY_CHECKPOINT')
    if override:
        return Path(override).expanduser()
    settings = read_settings() if settings is None else settings
    saved = settings.get('checkpoint')
    if settings.get('lifter') in (DEFAULT_MODEL, 'e08_adapter:create') and saved:
        path = Path(saved).expanduser()
        if path.is_file():
            return path
    for path in (BUNDLED_CHECKPOINT, DEFAULT_CHECKPOINT):
        if path.is_file():
            return path
    raise FileNotFoundError('The E08 model is missing from this installation. '
                            'Run the installer from the complete Motion Study demo package again.')


def verify_checkpoint(checkpoint: Path) -> str:
    if not checkpoint.is_file():
        raise FileNotFoundError(f'The configured E08 model is missing: {checkpoint}')
    digest = _sha256(checkpoint)
    if digest not in (CHECKPOINT_SHA256, INFERENCE_SHA256):
        raise ValueError('This is not the verified E08 epoch-5 checkpoint (SHA-256 differs)')
    return digest


class E08Lifter(E02Lifter):
    name = 'e08-context87'
    is_reconstruction = True

    def __init__(self, checkpoint: str | os.PathLike | None = None, device: str | None = None):
        self.checkpoint = resolve_checkpoint(checkpoint)
        # Verify identity before unpickling, including when an external path was supplied.
        self.checkpoint_sha256 = verify_checkpoint(self.checkpoint)

        import torch
        from reconstruction import alternating, model
        from motion_tool.frontend import pick_device

        saved = torch.load(self.checkpoint, map_location='cpu',
                           weights_only=self.checkpoint_sha256 == INFERENCE_SHA256)
        hashes = saved['provenance']['source_sha256']
        for key, module in [('alternating_model.py', alternating), ('frozen/model.py', model)]:
            if _sha256(Path(module.__file__)) != hashes[key]:
                raise ValueError(f'Packaged E08 architecture differs from the trained source: {key}')
        config = saved['config']
        if config['context'] != 87 or config['attention'] != 'factorized_alternating':
            raise ValueError('Expected E08 with 87-frame alternating attention')
        self.model = alternating.AlternatingReconstructor(**{k: config[k] for k in
            ['context', 'joints', 'width', 'heads', 'blocks', 'ffn_expansion']})
        self.model.load_state_dict(saved['model'], strict=True)
        self.context = int(config['context'])
        self.device = device or pick_device(os.environ.get('MOTION_STUDY_DEVICE', 'auto'))
        self.model = self.model.eval().requires_grad_(False).to(self.device)
        self.run_id = '5d16a15b'
        self.epoch = int(saved['state']['best_epoch'])
        self.label = f'E08 · 87-frame alternating attention · epoch {self.epoch}'

    def describe(self):
        return {**super().describe(), 'experiment': 'E08', 'epoch': self.epoch,
                'training_checkpoint_sha256': CHECKPOINT_SHA256,
                'attention': 'S-T-S-T', 'postprocessing': 'none beyond overlap averaging'}


def create():
    return E08Lifter()
