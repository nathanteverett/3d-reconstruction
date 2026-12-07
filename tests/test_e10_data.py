import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'experiments/E10'))
from data import ClipCache, GroupWindowSampler, audit_cache


def record(group, camera, frames=30):
    return {'video': f'data/train_set/S1/{group}_cam_{camera}.mp4',
            'group': f'train_set/S1/{group}', 'partition': 'train_set',
            'expected_frames_from_metadata': frames, 'fps': 60.0}


class DataTests(unittest.TestCase):
    def test_balances_groups_despite_camera_and_duration_imbalance(self):
        records = [record('A_0', 1, 27)] + [record('B_0', i, 200) for i in range(8)]
        sampler = GroupWindowSampler(records)
        draws = sampler.sample(12000)
        fraction_a = sum('/A_0_' in name for name, _ in draws)/len(draws)
        self.assertLess(abs(fraction_a-.5), .025)
        for name, start in draws:
            self.assertTrue(0 <= start <= (0 if '/A_0_' in name else 173))
        first = GroupWindowSampler(records, seed=9)
        second = GroupWindowSampler(list(reversed(records)), seed=9)
        self.assertEqual(first.sample(100), second.sample(100))
        state = first.rng.bit_generator.state
        expected = first.sample(20)
        first.rng.bit_generator.state = state
        self.assertEqual(first.sample(20), expected)

    def test_rejects_held_out_records(self):
        held_out = {**record('A_0', 1), 'partition': 'test_set'}
        with self.assertRaises(ValueError):
            GroupWindowSampler([held_out])

    def test_cache_preserves_sequence_masks_and_rejects_corruption(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root/'contract.json').write_text(json.dumps({'sha256': 'contract'}))
            r = record('A_0', 1)
            path = root/'clips'/Path(r['video']).with_suffix('.npz')
            path.parent.mkdir(parents=True)
            x = np.broadcast_to(np.arange(30, dtype=np.float32)[:, None, None], (30, 13, 3)).copy()
            y = x.copy()
            valid = np.ones((30, 13), dtype=bool)
            valid[4, 0] = False
            y[4, 0] = np.nan
            np.savez_compressed(path, x=x, y=y, valid=valid, fps=60.)
            path.with_suffix('.json').write_text(json.dumps({'video': r['video'], 'frames': 30,
                'contract_sha256': 'contract', 'cache_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                'valid_targets': int(valid.sum()), 'total_targets': valid.size}))
            cache = ClipCache(root, [r])
            bx, by, mask = cache.batch([(r['video'], 3)])
            np.testing.assert_array_equal(bx[0, :, 0, 0], np.arange(3, 30))
            self.assertFalse(mask[0, 1, 0])
            self.assertTrue(np.isnan(by[0, 1, 0]).all())
            self.assertTrue(audit_cache(cache)['cache_ready'])
            with self.assertRaises(ValueError):
                cache.batch([(r['video'], 4)])
            path.write_bytes(b'corrupt')
            audited = audit_cache(ClipCache(root, [r]))
            self.assertFalse(audited['cache_ready'])
            self.assertEqual(len(audited['errors']), 1)


if __name__ == '__main__':
    unittest.main()
