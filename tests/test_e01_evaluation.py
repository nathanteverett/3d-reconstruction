"""Verify overlapping windows are combined before unique-frame metrics."""
import sys
import unittest
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'experiments/E01'))
from train import evaluate


class LocalPositionModel(torch.nn.Module):
    def forward(self, x):
        result = torch.zeros_like(x)
        result[..., 0] = torch.arange(x.shape[1])[None, :, None]
        return result


class EvaluationTests(unittest.TestCase):
    def test_overlapping_predictions_are_averaged_and_frames_counted_once(self):
        x = torch.zeros(5, 13, 3)
        valid = torch.ones(5, 13, dtype=torch.bool)
        prediction, metrics = evaluate(LocalPositionModel(), x, x, valid,
                                       {'context': 3, 'batch_size': 2}, torch.device('cpu'))
        np.testing.assert_allclose(prediction[:, 0, 0], [0, .5, 1, 1.5, 2])
        self.assertAlmostEqual(metrics['coordinate_rmse_mm'], 1000 * np.sqrt(.5), places=5)


if __name__ == '__main__':
    unittest.main()
