"""Checks for consequential model and supervision mistakes, without external services."""
import sys
import unittest
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from reconstruction.model import Reconstructor, position_mse


class ReconstructionTests(unittest.TestCase):
    def test_future_frame_can_affect_earlier_prediction(self):
        torch.manual_seed(42)
        model = Reconstructor(context=3, joints=2, width=16, heads=2, blocks=1)
        x = torch.randn(1, 3, 2, 3, requires_grad=True)
        y = model(x)
        self.assertEqual(y.shape, x.shape)
        y[0, 0, 0].sum().backward()
        self.assertGreater(float(x.grad[0, -1].abs().sum()), 1e-8)

    def test_invalid_targets_neither_pollute_loss_nor_receive_gradient(self):
        prediction = torch.tensor([[[1., 2., 3.], [4., 5., 6.]]], requires_grad=True)
        target = torch.tensor([[[0., 0., 0.], [float('nan')] * 3]])
        mask = torch.tensor([[True, False]])
        loss = position_mse(prediction, target, mask)
        self.assertAlmostEqual(float(loss.detach()), 14 / 3, places=5)
        loss.backward()
        self.assertTrue(bool(torch.isfinite(prediction.grad).all()))
        self.assertEqual(float(prediction.grad[0, 1].abs().sum()), 0.)
        with self.assertRaises(ValueError):
            position_mse(prediction, target, torch.zeros_like(mask))

    def test_context_is_explicit_and_each_model_has_its_own_table(self):
        short = Reconstructor(context=3, joints=2, width=16, heads=2, blocks=1)
        long = Reconstructor(context=5, joints=2, width=16, heads=2, blocks=1)
        self.assertEqual(long.time_position.shape[1], 5)
        self.assertNotEqual(short.time_position.data_ptr(), long.time_position.data_ptr())
        with self.assertRaises(ValueError):
            short(torch.randn(1, 5, 2, 3))


if __name__ == "__main__":
    unittest.main()
