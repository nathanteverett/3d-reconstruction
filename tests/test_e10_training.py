import math
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'experiments/E10'))
from checkpointing import save_checkpoint, restore_checkpoint
from data import EpochWindows
from training_ops import learning_rate, add_predictions, score_prediction, metrics_from_sums


def record(name, frames):
    return {'video': f'data/train_set/S1/{name}_cam_1.mp4', 'partition': 'train_set',
            'group': f'train_set/S1/{name}', 'expected_frames_from_metadata': frames}


class FullTrainingTests(unittest.TestCase):
    def test_epoch_visits_every_window_once_and_resumes_at_exact_position(self):
        records = [record('A', 27), record('B', 30), record('C', 34)]
        windows = EpochWindows(records)
        expected = {(r['video'], start) for r in records for start in range(r['expected_frames_from_metadata']-26)}
        order = windows.order(0)
        draws = windows.selections(order)
        self.assertEqual(set(draws), expected)
        self.assertEqual(len(draws), len(expected))
        reloaded = EpochWindows(list(reversed(records)))
        self.assertEqual(windows.selections(order[7:]), reloaded.selections(reloaded.order(0)[7:]))
        self.assertFalse(np.array_equal(order, windows.order(1)))
        batches = [draws[i:i+4] for i in range(0, len(draws), 4)]
        self.assertEqual(sum(map(len, batches)), len(expected))
        self.assertEqual(len(batches[-1]), 1)
        with self.assertRaises(ValueError):
            EpochWindows([{**records[0], 'partition': 'test_set'}])

    def test_warmup_cosine_endpoints_and_monotonicity(self):
        values = [learning_rate(u, 100, 10, .001, .00001) for u in range(1, 101)]
        self.assertAlmostEqual(values[0], .0001)
        self.assertAlmostEqual(values[9], .001)
        self.assertAlmostEqual(values[-1], .00001)
        self.assertTrue(np.all(np.diff(values[:10]) > 0))
        self.assertTrue(np.all(np.diff(values[9:]) < 0))

    def test_overlap_is_averaged_before_unique_frame_metric_and_nan_masking(self):
        accumulated = np.zeros((4, 13, 3)); counts = np.zeros(4, dtype=int)
        predictions = np.stack([np.ones((3, 13, 3)), np.full((3, 13, 3), 3.)])
        add_predictions(accumulated, counts, [0, 1], predictions)
        averaged = accumulated/counts[:, None, None]
        np.testing.assert_array_equal(averaged[:, 0, 0], [1, 2, 2, 3])
        target = np.zeros_like(averaged); valid = np.ones((4, 13), dtype=bool)
        target[:, 0] = np.nan; valid[:, 0] = False
        sse, coordinates = score_prediction(averaged, target, valid)
        metrics = metrics_from_sums(sse, coordinates)
        self.assertAlmostEqual(metrics['coordinate_rmse_mm'], math.sqrt(4.5)*1000)
        self.assertIsNone(metrics['per_joint_coordinate_rmse_mm'][0])
        self.assertEqual(metrics['valid_coordinates'], 4*12*3)

    def test_checkpoint_restores_optimizer_rng_and_schedule_position(self):
        torch.manual_seed(42)
        model = torch.nn.Linear(3, 2)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
        config = {'epochs': 2}; identity = {'source': 'frozen'}

        def step(m, opt, index):
            opt.param_groups[0]['lr'] = learning_rate(index, 20, 2, .001, .00001)
            x = torch.randn(4, 3)
            opt.zero_grad(); m(x).square().mean().backward(); opt.step()

        for index in range(1, 4):
            step(model, optimizer, index)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'checkpoint.pt'
            save_checkpoint(path, model, optimizer, {'update': 3, 'next_window': 12}, config, 'cpu', identity)
            for index in range(4, 8):
                step(model, optimizer, index)
            restored = torch.nn.Linear(3, 2)
            opt = torch.optim.AdamW(restored.parameters(), lr=.001)
            state = restore_checkpoint(path, restored, opt, config, 'cpu', identity)
            self.assertEqual(state['next_window'], 12)
            for index in range(state['update']+1, 8):
                step(restored, opt, index)
            for expected, actual in zip(model.parameters(), restored.parameters()):
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            with self.assertRaises(ValueError):
                restore_checkpoint(path, restored, opt, config, 'cpu', {'source': 'changed'})


if __name__ == '__main__':
    unittest.main()
