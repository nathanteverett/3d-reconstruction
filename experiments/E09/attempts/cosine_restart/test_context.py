import sys
import unittest
from pathlib import Path
import numpy as np
import torch

ROOT = next(p for p in Path(__file__).resolve().parents if (p/'src/reconstruction/model.py').exists())
sys.path.insert(0, str(ROOT/'src'))
sys.path.append(str(ROOT/'experiments/E02'))
sys.path.append(str(ROOT/'experiments/E04'))
from protocol import HERE, read, eligible_records, load_baseline, records_for
from data import EpochWindows
from alternating_model import AlternatingReconstructor
from evaluate_final import predict


class ContextTests(unittest.TestCase):
    def test_eligibility_boundary_and_full_window_enumeration(self):
        records = [{'video':f'data/train_set/clip_{n}', 'partition':'train_set',
                    'group':f'train_set/group_{n}', 'expected_frames_from_metadata':n}
                   for n in [86,87,88]]
        kept = eligible_records(records,87)
        self.assertEqual([r['expected_frames_from_metadata'] for r in kept],[87,88])
        windows = EpochWindows(kept,87,42)
        self.assertEqual(len(windows),3)
        self.assertEqual(windows.selections([0,1,2]),[
            ('data/train_set/clip_87',0),('data/train_set/clip_88',0),('data/train_set/clip_88',1)])
        self.assertEqual(sorted(windows.order(0).tolist()),[0,1,2])

    def test_baseline_uses_own_context_and_architecture(self):
        cfg=read(HERE/'config.json')
        baseline=load_baseline(cfg,'cpu')
        self.assertEqual(baseline.context,87)
        self.assertIsInstance(baseline,AlternatingReconstructor)
        model=AlternatingReconstructor(context=87)
        self.assertEqual(sum(p.numel() for p in model.parameters()),807043)
        self.assertEqual(model.time_position.shape[1],87)

    def test_manifest_coverage_and_test_guard(self):
        cfg=read(HERE/'config.json')
        train=records_for(cfg,'train_set');valid=records_for(cfg,'valid_set')
        self.assertEqual(len(EpochWindows(train,87)),458317)
        self.assertEqual(len(valid),1152)
        self.assertEqual(sum(r['expected_frames_from_metadata'] for r in valid),293584)
        with self.assertRaises(ValueError):records_for(cfg,'test_set')

    @unittest.skipUnless(torch.backends.mps.is_available(),'MPS required')
    def test_stitching_covers_endpoints_and_partial_final_batch(self):
        class Identity(torch.nn.Module):
            context=87
            def forward(self,x):return x
        model=Identity()
        for frames in [87,88,130]:
            x=np.random.default_rng(frames).standard_normal((frames,13,3)).astype(np.float32)
            np.testing.assert_allclose(predict(model,x,4),x,atol=0,rtol=0)
        with self.assertRaises(ValueError):predict(model,np.zeros((86,13,3),dtype=np.float32),4)


if __name__ == '__main__':unittest.main()
