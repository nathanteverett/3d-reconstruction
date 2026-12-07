"""Mix original clips with cached real detector responses to image occlusion."""
import hashlib
import json
from pathlib import Path

import numpy as np
from occlusion import rng_for


class OcclusionCache:
    def __init__(self, root, records, original_root):
        self.root = Path(root)
        self.original_root = Path(original_root)
        self.records = {r['video']: r for r in records}
        self.contract = json.loads((self.root/'contract.json').read_text())['sha256']
        self.memory = {}

    def load(self, video):
        record = self.records[video]  # Partition boundary enforced here.
        if video not in self.memory:
            relative = Path(video).with_suffix('.npz')
            path = self.root/'occlusions'/relative
            meta = json.loads(path.with_suffix('.json').read_text())
            original = self.original_root/'clips'/relative
            if (meta['contract_sha256'] != self.contract or
                    hashlib.sha256(path.read_bytes()).hexdigest() != meta['output_sha256'] or
                    hashlib.sha256(original.read_bytes()).hexdigest() != meta['input_sha256']):
                raise ValueError('Occlusion cache identity mismatch')
            if meta['frames'] != record['expected_frames_from_metadata']:
                raise ValueError('Occlusion source length mismatch')
            event = meta['event']; a, b = event['start'], event['stop']
            if not 0 <= a < b <= meta['frames']:
                raise ValueError('Invalid intervention interval')
            with np.load(path, allow_pickle=False) as stored:
                clean, occluded = (stored[k].copy() for k in ['clean', 'occluded'])
            for data in [clean, occluded]:
                if data.shape != (b-a, 13, 3) or data.dtype != np.float32 or not np.isfinite(data).all():
                    raise ValueError('Invalid cached detector outputs')
                data.setflags(write=False)
            self.memory[video] = (clean, occluded, meta)
        return self.memory[video]

    def overlay(self, x, video, start, variant):
        if variant not in {'clean', 'occluded'}:
            raise ValueError('Unknown input variant')
        clean, occluded, meta = self.load(video)
        a, b = meta['event']['start'], meta['event']['stop']
        left, right = max(start, a), min(start+len(x), b)
        result = x.copy()
        if left < right:
            data = clean if variant == 'clean' else occluded
            result[left-start:right-start] = data[left-a:right-a]
        return result, max(0, right-left)


def training_batch(cache, occlusions, selections, indices, epoch, settings):
    # The original sampler still visits every full window once per epoch.
    # Only the selected input copy changes; labels and scores are never invented.
    x, y, valid = cache.batch(selections)
    events = []
    for i, ((video, start), index) in enumerate(zip(selections, indices)):
        selected = rng_for(settings['seed'], int(index), epoch).random() < settings['synthetic_window_probability']
        changed = 0
        if selected:
            x[i], changed = occlusions.overlay(x[i], video, start, 'occluded')
        events.append({'selected': bool(selected), 'frames': changed})
    return (x, y, valid), events
