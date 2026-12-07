"""Frozen-cache loading, full-coverage epochs, and the archived preparation sampler."""
from collections import OrderedDict, defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np


def read_manifest(path, partition):
    if partition not in {'train_set', 'valid_set', 'test_set'}:
        raise ValueError('An explicit supplied partition is required')
    records = json.loads(Path(path).read_text())
    names = [r['video'] for r in records]
    if len(set(names)) != len(names):
        raise ValueError('Duplicate clip identity in manifest')
    for r in records:
        if not r['video'].startswith(f"data/{r['partition']}/") or not r['group'].startswith(r['partition']+'/'):
            raise ValueError('Clip/group partition disagrees with manifest')
    selected = sorted((r for r in records if r['partition'] == partition), key=lambda r: r['video'])
    if not selected:
        raise ValueError('Empty partition')
    return selected


class ClipCache:
    """Hash-check before first use; retain a bounded number of decoded clips in RAM."""
    def __init__(self, root, records, context=27, capacity=32):
        self.root = Path(root)
        self.contract = json.loads((self.root/'contract.json').read_text())['sha256']
        self.records = {r['video']: r for r in records}
        if len(self.records) != len(records) or not records:
            raise ValueError('Empty or duplicate clip records')
        if context < 1 or capacity < 1:
            raise ValueError('Context and cache capacity must be positive')
        self.context, self.capacity = context, capacity
        self.memory = OrderedDict()

    def load(self, video):
        record = self.records[video]  # Disallows sampling from another partition.
        if video in self.memory:
            self.memory.move_to_end(video)
            return self.memory[video]
        path = self.root/'clips'/Path(video).with_suffix('.npz')
        sidecar = json.loads(path.with_suffix('.json').read_text())
        frames = record['expected_frames_from_metadata']
        if (sidecar['video'], sidecar['frames'], sidecar['contract_sha256']) != (video, frames, self.contract):
            raise ValueError(f'Cache identity/frames/contract mismatch: {video}')
        if hashlib.sha256(path.read_bytes()).hexdigest() != sidecar['cache_sha256']:
            raise ValueError(f'Cache hash mismatch: {video}')
        with np.load(path, allow_pickle=False) as saved:
            x, y, valid = (saved[k] for k in ('x', 'y', 'valid'))
            fps = float(saved['fps'])
        if x.shape != (frames, 13, 3) or y.shape != x.shape or valid.shape != (frames, 13):
            raise ValueError(f'Invalid array shapes: {video}')
        if x.dtype != np.float32 or y.dtype != np.float32 or valid.dtype != np.bool_:
            raise ValueError(f'Unexpected array dtypes: {video}')
        if frames < self.context or not np.isfinite(x).all() or not np.isfinite(y[valid]).all():
            raise ValueError(f'Short clip or nonfinite input/supervised target: {video}')
        if not np.isfinite(fps) or fps <= 0 or fps != record['fps']:
            raise ValueError(f'Frame rate mismatch: {video}')
        if int(valid.sum()) != sidecar['valid_targets'] or valid.size != sidecar['total_targets']:
            raise ValueError(f'Label validity counts changed: {video}')
        self.memory[video] = (x, y, valid)
        if len(self.memory) > self.capacity:
            self.memory.popitem(last=False)
        return self.memory[video]

    def batch(self, selections):
        values = []
        for video, start in selections:
            arrays = self.load(video)
            if start < 0 or start+self.context > len(arrays[0]):
                raise ValueError('Window must stay inside one recording view')
            values.append(tuple(a[start:start+self.context] for a in arrays))
        if not values:
            raise ValueError('Empty batch')
        return tuple(np.stack([v[k] for v in values]) for k in range(3))


class GroupWindowSampler:
    """Historical preparation sampler; superseded for the full-data training run."""
    def __init__(self, records, context=27, seed=42):
        groups = defaultdict(list)
        names = set()
        for record in records:
            if record['partition'] != 'train_set' or not record['group'].startswith('train_set/') or not record['video'].startswith('data/train_set/'):
                raise ValueError('Training sampler accepts only training records')
            if record['video'] in names or record['expected_frames_from_metadata'] < context:
                raise ValueError('Duplicate clip or clip shorter than context')
            names.add(record['video'])
            groups[record['group']].append(record)
        if not groups or context < 1:
            raise ValueError('No training groups or invalid context')
        self.groups = [sorted(groups[g], key=lambda r: r['video']) for g in sorted(groups)]
        self.context = context
        self.rng = np.random.default_rng(seed)

    def sample(self, count):
        if count < 1:
            raise ValueError('Batch size must be positive')
        selections = []
        for _ in range(count):
            views = self.groups[int(self.rng.integers(len(self.groups)))]
            clip = views[int(self.rng.integers(len(views)))]
            start = int(self.rng.integers(clip['expected_frames_from_metadata']-self.context+1))
            selections.append((clip['video'], start))
        return selections


class EpochWindows:
    """Enumerate every training window once per epoch, keeping time ordered within it."""
    def __init__(self, records, context=27, seed=42):
        self.records = sorted(records, key=lambda r: r['video'])
        if not self.records or context < 1:
            raise ValueError('Empty training set or invalid context')
        names = set()
        for r in self.records:
            if (r['partition'] != 'train_set' or not r['video'].startswith('data/train_set/')
                    or not r['group'].startswith('train_set/') or r['video'] in names
                    or r['expected_frames_from_metadata'] < context):
                raise ValueError('Epochs require unique, sufficiently long training clips')
            names.add(r['video'])
        self.context, self.seed = context, seed
        self.ends = np.cumsum([r['expected_frames_from_metadata']-context+1 for r in self.records])
        self.starts = np.r_[0, self.ends[:-1]]

    def __len__(self):
        return int(self.ends[-1])

    def order(self, epoch):
        if epoch < 0:
            raise ValueError('Epoch must be nonnegative')
        return np.random.default_rng(np.random.SeedSequence([self.seed, epoch])).permutation(len(self))

    def selections(self, indices):
        indices = np.asarray(indices, dtype=np.int64)
        if indices.ndim != 1 or np.any(indices < 0) or np.any(indices >= len(self)):
            raise ValueError('Window index outside training set')
        clips = np.searchsorted(self.ends, indices, side='right')
        return [(self.records[int(c)]['video'], int(i-self.starts[c])) for i, c in zip(indices, clips)]


def audit_cache(cache):
    """Account for every requested clip; errors are reported rather than filtered out."""
    result = {'expected_clips': len(cache.records), 'verified_clips': 0, 'frames': 0,
              'valid_targets': 0, 'total_targets': 0, 'windows_without_targets': 0, 'errors': []}
    for video in sorted(cache.records):
        try:
            x, _, valid = cache.load(video)
            prefix = np.r_[0, np.cumsum(valid.sum(axis=1))]
            empty = prefix[cache.context:]-prefix[:-cache.context] == 0
            result['verified_clips'] += 1
            result['frames'] += len(x)
            result['valid_targets'] += int(valid.sum())
            result['total_targets'] += valid.size
            result['windows_without_targets'] += int(empty.sum())
        except (OSError, ValueError, KeyError) as error:
            result['errors'].append({'video': video, 'error': str(error)})
    result['cache_ready'] = (not result['errors'] and result['windows_without_targets'] == 0)
    result['scope'] = 'Cache integrity and array checks only; does not certify split independence.'
    return result
