"""Exercise continuation completeness and corrupt/partial cache handling."""
import hashlib
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

spec = importlib.util.spec_from_file_location('policy', Path(__file__).resolve().parents[1]/'experiments/E10/continuation_policy.py')
policy = importlib.util.module_from_spec(spec)
spec.loader.exec_module(policy)


class ContinuationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.expected = {f'data/train_set/S1/clip_{i}_cam_1.mp4': 30+i for i in range(8)}

    def cache(self, name, *, corrupt=False, sidecar=True):
        p = self.root/'clips'/Path(name).with_suffix('.npz')
        p.parent.mkdir(parents=True, exist_ok=True)
        content = b'verified-cache-payload'
        p.write_bytes(content+(b'corrupt' if corrupt else b''))
        if sidecar:
            p.with_suffix('.json').write_text(json.dumps({'video': name, 'frames': self.expected[name],
                'contract_sha256': 'frozen', 'cache_sha256': hashlib.sha256(content).hexdigest()}))

    def test_resume_keeps_original_shard_assignment_and_counts_completed_frames(self):
        names = sorted(self.expected)
        for i in [0, 1, 2, 4, 5, 6]:
            self.cache(names[i])
        coverage = policy.scan_cache(self.root, self.expected, 'frozen', verify_hashes=True)
        self.assertEqual(policy.stage_action(self.expected, coverage, 0), ('continue', [3]))
        self.assertEqual(coverage['completed_frames'], sum(self.expected[names[i]] for i in [0, 1, 2, 4, 5, 6]))

    def test_partial_output_is_resumed_and_corruption_stops(self):
        name = sorted(self.expected)[0]
        self.cache(name, sidecar=False)
        coverage = policy.scan_cache(self.root, self.expected, 'frozen', verify_hashes=True)
        self.assertIn(name, coverage['missing'])
        self.cache(name, corrupt=True)
        coverage = policy.scan_cache(self.root, self.expected, 'frozen', verify_hashes=True)
        self.assertEqual(policy.stage_action(self.expected, coverage, 0), ('needs_review', []))

    def test_complete_requires_every_clip_and_budget_exhaustion_is_not_success(self):
        coverage = policy.scan_cache(self.root, self.expected, 'frozen', verify_hashes=True)
        self.assertEqual(policy.stage_action(self.expected, coverage, 2), ('needs_review', []))
        for name in self.expected:
            self.cache(name)
        coverage = policy.scan_cache(self.root, self.expected, 'frozen', verify_hashes=True)
        self.assertEqual(policy.stage_action(self.expected, coverage, 2), ('complete', []))
        self.assertEqual(coverage['completed_frames'], sum(self.expected.values()))


if __name__ == '__main__':
    unittest.main()
