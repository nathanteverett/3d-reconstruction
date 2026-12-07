"""Use the verified local E08 checkpoint in Motion Study without copying weights."""
from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path

from motion_tool.e02 import E02Lifter, _sha256

HERE = Path(__file__).resolve().parent
EXPERIMENT = HERE.parent
ROOT = EXPERIMENT.parents[1]
RUN = EXPERIMENT / 'runs' / '5d16a15b'


class E08Lifter(E02Lifter):
    """Reuse the app's complete-window inference with E08's alternating model."""

    name = 'e08-context87'
    is_reconstruction = True

    def __init__(self, device=None):
        import torch
        from motion_tool.frontend import pick_device

        self.checkpoint = RUN / 'best.pt'
        self.checkpoint_sha256 = _sha256(self.checkpoint)
        expected = json.loads((RUN / 'comparison.json').read_text())['identity']['checkpoint_sha256']
        if self.checkpoint_sha256 != expected:
            raise ValueError('The E08 checkpoint differs from the verified final evaluation')
        saved = torch.load(self.checkpoint, map_location='cpu', weights_only=False)
        config = saved['config']
        source_hashes = saved['provenance']['source_sha256']
        for key, path in [('alternating_model.py', EXPERIMENT / 'alternating_model.py'),
                          ('frozen/model.py', ROOT / 'src/reconstruction/model.py')]:
            if _sha256(path) != source_hashes[key]:
                raise ValueError(f'Trained E08 model source changed: {path}')
        if config['context'] != 87 or config['attention'] != 'factorized_alternating':
            raise ValueError('Expected the completed 87-frame alternating E08 model')

        spec = importlib.util.spec_from_file_location('_motion_study_e08_model',
                                                      EXPERIMENT / 'alternating_model.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.model = module.AlternatingReconstructor(**{k: config[k] for k in
            ['context', 'joints', 'width', 'heads', 'blocks', 'ffn_expansion']})
        self.model.load_state_dict(saved['model'], strict=True)
        self.context = config['context']
        self.device = device or pick_device(os.environ.get('MOTION_STUDY_DEVICE', 'auto'))
        self.model = self.model.eval().requires_grad_(False).to(self.device)
        self.run_id = RUN.name
        self.epoch = saved['state']['best_epoch']
        self.label = f'E08 · 87-frame alternating attention · epoch {self.epoch}'

    def describe(self):
        return {**super().describe(), 'experiment': 'E08', 'epoch': self.epoch,
                'attention': 'S-T-S-T', 'postprocessing': 'none beyond overlap averaging'}


def create():
    return E08Lifter()
