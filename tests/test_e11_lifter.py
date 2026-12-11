"""Checkpoint identity and parity with the frozen E11 implementation."""
import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from motion_tool.e11 import BUNDLED_CHECKPOINT, DEFAULT_CHECKPOINT, E11Lifter, resolve_checkpoint
from motion_tool.lifting import LiftInput

ROOT = Path(__file__).resolve().parents[1]


class E11IdentityTests(unittest.TestCase):
    def test_packaged_weights_resolve_without_workspace_or_saved_paths(self):
        with tempfile.TemporaryDirectory() as temp, mock.patch.dict('os.environ', {}, clear=True):
            bundled = Path(temp) / 'e11.pt'
            bundled.touch()
            with mock.patch('motion_tool.e11.BUNDLED_CHECKPOINT', bundled), \
                    mock.patch('motion_tool.e11.DEFAULT_CHECKPOINT', Path(temp) / 'missing-research.pt'):
                self.assertEqual(resolve_checkpoint(settings={}), bundled)
                self.assertEqual(resolve_checkpoint(settings={
                    'lifter': 'motion_tool.e11:create', 'checkpoint': '/missing/old-machine.pt'}), bundled)
                self.assertEqual(resolve_checkpoint('/explicit/override.pt', settings={}), Path('/explicit/override.pt'))

    def test_incomplete_install_does_not_silently_fall_back_to_2d(self):
        with tempfile.TemporaryDirectory() as temp, mock.patch.dict('os.environ', {}, clear=True), \
                mock.patch('motion_tool.e11.BUNDLED_CHECKPOINT', Path(temp) / 'missing.pt'), \
                mock.patch('motion_tool.e11.DEFAULT_CHECKPOINT', Path(temp) / 'research.pt'):
            with self.assertRaisesRegex(FileNotFoundError, 'complete Motion Study demo package'):
                resolve_checkpoint(settings={})

    def test_rejects_unknown_checkpoint_before_deserializing(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'weights.pt'
            path.write_bytes(b'not the verified checkpoint')
            with mock.patch('torch.load') as load:
                with self.assertRaisesRegex(ValueError, 'SHA-256 differs'):
                    E11Lifter(path, device='cpu')
                load.assert_not_called()


@unittest.skipUnless(DEFAULT_CHECKPOINT.is_file(), 'local E11 checkpoint not distributed')
class E11ParityTests(unittest.TestCase):
    @unittest.skipUnless(BUNDLED_CHECKPOINT.is_file(), 'compact demo weights not present')
    def test_compact_inference_weights_match_original_model_exactly(self):
        import torch
        original = E11Lifter(DEFAULT_CHECKPOINT, device='cpu')
        packaged = E11Lifter(BUNDLED_CHECKPOINT, device='cpu')
        sample = torch.randn(1, 87, 13, 3)
        with torch.inference_mode():
            torch.testing.assert_close(original.model(sample), packaged.model(sample), rtol=0, atol=0)
        self.assertEqual(original.describe()['training_checkpoint_sha256'],
                         packaged.describe()['training_checkpoint_sha256'])

    def test_packaged_model_matches_training_model_and_respects_detection_gaps(self):
        import torch

        lifter = E11Lifter(DEFAULT_CHECKPOINT, device='cpu')
        source = ROOT / 'experiments/E11/frozen/alternating_model.py'
        spec = importlib.util.spec_from_file_location('frozen_e11_for_test', source)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        reference = module.AlternatingReconstructor(context=87).eval()
        reference.load_state_dict(lifter.model.state_dict())
        rng = np.random.default_rng(8)
        inputs = rng.normal(0, .2, (175, 13, 3)).astype(np.float32)
        inputs[:, :, 2] = .9
        with torch.inference_mode():
            sample = torch.from_numpy(inputs[:87][None])
            torch.testing.assert_close(lifter.model(sample), reference(sample), rtol=0, atol=0)
        inputs[87] = np.nan
        data = LiftInput(inputs=inputs, xy=np.zeros((175, 13, 2)), scores=np.zeros((175, 13)),
                         timestamps=np.arange(175) / 30, fps=30, image_size=(1920, 1080))
        output = lifter.lift(data)
        self.assertTrue(np.isnan(output[87]).all())
        self.assertTrue(np.isfinite(output[:87]).all() and np.isfinite(output[88:]).all())
        self.assertEqual(lifter.epoch, 5)
        self.assertEqual(lifter.describe()['attention'], 'S-T-S-T')


if __name__ == '__main__':
    unittest.main()
