#!/usr/bin/env python3
"""Prepare E11 inference weights for the local demo package; never publish them."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
TRAINING_SHA256 = '7677b1ee73f0622560832aa0b5ad5e0ab48e3861bf3a02f717ad8a3afd0c39b9'


def export(source: Path, output: Path) -> dict:
    if hashlib.sha256(source.read_bytes()).hexdigest() != TRAINING_SHA256:
        raise ValueError('Expected the verified E11 epoch-5 training checkpoint')
    saved = torch.load(source, map_location='cpu', weights_only=True)
    payload = {
        'format': 'motion-study-e11-inference-v1',
        'training_checkpoint_sha256': TRAINING_SHA256,
        'run_id': '6a2c7828',
        'model': {key: value.detach().cpu().contiguous().clone() for key, value in saved['model'].items()},
        'config': {key: saved['config'][key] for key in
                   ['attention', 'context', 'joints', 'width', 'heads', 'blocks', 'ffn_expansion']},
        'state': {'best_epoch': saved['state']['best_epoch']},
        'provenance': {'source_sha256': {key: saved['provenance']['source_sha256'][key]
                                       for key in ['experiments/E11/frozen/alternating_model.py', 'src/reconstruction/model.py']}},
    }
    buffer = io.BytesIO()
    torch.save(payload, buffer)
    data = buffer.getvalue()
    restored = torch.load(io.BytesIO(data), map_location='cpu', weights_only=True)
    for key, value in saved['model'].items():
        torch.testing.assert_close(restored['model'][key], value, rtol=0, atol=0)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix('.tmp')
    temporary.write_bytes(data)
    temporary.replace(output)
    manifest = {'format': payload['format'], 'sha256': hashlib.sha256(data).hexdigest(),
                'bytes': len(data), 'training_checkpoint_sha256': TRAINING_SHA256,
                'run_id': '6a2c7828', 'epoch': saved['state']['best_epoch'], 'inference_only': True}
    output.with_suffix('.json').write_text(json.dumps(manifest, indent=2) + '\n')
    return {'output': str(output), **manifest,
            'tensor_parity': 'exact',
            'optimizer_or_dataset_metadata_included': False}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=ROOT / 'experiments/E11/runs/6a2c7828/best.pt')
    parser.add_argument('--output', type=Path, default=ROOT / 'src/motion_tool/weights/e11.pt')
    args = parser.parse_args()
    print(json.dumps(export(args.source, args.output), indent=2))
