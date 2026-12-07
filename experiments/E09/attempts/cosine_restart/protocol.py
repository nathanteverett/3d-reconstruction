"""Explicit fixed-window eligibility and independently configured E08 control."""
import hashlib
import json
from pathlib import Path

import torch
from alternating_model import AlternatingReconstructor

HERE = Path(__file__).resolve().parent
ROOT = next(p for p in HERE.parents if (p/'src/reconstruction/model.py').exists())
BASE = ROOT/'experiments/E02'
CONTROL = ROOT/'experiments/E08'
MODEL_KEYS = ['context', 'joints', 'width', 'heads', 'blocks', 'ffn_expansion']


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def eligible_records(records, context):
    if context < 1:
        raise ValueError('Positive context required')
    return [r for r in records if r['expected_frames_from_metadata'] >= context]


def records_for(config, partition):
    from data import read_manifest
    if partition not in {'train_set', 'valid_set'}:
        raise ValueError('This experiment must not access test data')
    records = eligible_records(read_manifest(BASE/'cache/clip_manifest.json', partition), config['context'])
    expected = config['expected_training_clips' if partition == 'train_set' else 'expected_validation_clips']
    if len(records) != expected:
        raise ValueError('Eligibility coverage changed')
    return records


def baseline_checkpoint(config):
    path = CONTROL/'runs'/config['baseline_run']/'best.pt'
    if sha(path) != config['baseline_checkpoint_sha256']:
        raise ValueError('E08 baseline checkpoint changed')
    return torch.load(path, map_location='cpu', weights_only=False)


def load_baseline(config, device='mps'):
    checkpoint = baseline_checkpoint(config)
    cfg = checkpoint['config']
    if cfg['context'] != 87 or cfg['attention'] != 'factorized_alternating':
        raise ValueError('Expected the original 87-frame alternating E08 control')
    model = AlternatingReconstructor(**{k: cfg[k] for k in MODEL_KEYS})
    model.load_state_dict(checkpoint['model'])
    return model.eval().requires_grad_(False).to(device)
