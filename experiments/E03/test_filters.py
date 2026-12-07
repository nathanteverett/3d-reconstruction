"""Behavior checks for causal motion filtering and physical-time metrics."""
import json
from pathlib import Path
import unittest
import numpy as np
from filters import four_conditions
from evaluate import metrics

SETTINGS = json.loads((Path(__file__).parent/'config.json').read_text())['filter']


class FilterTests(unittest.TestCase):
    def fixture(self, fps=60, n=180):
        t = np.arange(n)/fps
        x = np.zeros((n, 2, 3), np.float32)
        x[..., 0] = (0.2*t)[:, None]
        x[..., 1] = (-0.1*t)[:, None]
        x[..., 2] = 1.05
        return x, t

    def test_constant_velocity_and_confidence(self):
        x, t = self.fixture()
        out, diagnostic = four_conditions(x, t, SETTINGS)
        self.assertTrue(np.array_equal(out['control'], x))
        self.assertFalse(diagnostic['rejected'].any())
        self.assertTrue(np.array_equal(out['gate'], x))
        np.testing.assert_allclose(out['kalman'][60:, :, :2], x[60:, :, :2], atol=1e-4)
        for value in out.values():
            self.assertTrue(np.array_equal(value[..., 2], x[..., 2]))

    def test_gross_outlier_rejected_and_raw_accepted_preserved(self):
        x, t = self.fixture()
        truth = x.copy(); x[90, 0, :2] += 2
        out, diagnostic = four_conditions(x, t, SETTINGS)
        self.assertTrue(diagnostic['rejected'][90, 0])
        self.assertLess(np.linalg.norm(out['gate'][90,0,:2]-truth[90,0,:2]), .01)
        self.assertLess(np.linalg.norm(out['both'][90,0,:2]-truth[90,0,:2]), .01)
        self.assertGreater(np.linalg.norm(out['kalman'][90,0,:2]-truth[90,0,:2]), .1)
        mask = ~diagnostic['rejected']
        np.testing.assert_array_equal(out['gate'][mask], x[mask])

    def test_future_does_not_change_past(self):
        x, t = self.fixture()
        a, _ = four_conditions(x, t, SETTINGS)
        x[100:, :, :2] += 100
        b, _ = four_conditions(x, t, SETTINGS)
        for condition in a:
            np.testing.assert_array_equal(a[condition][:100], b[condition][:100])

    def test_long_outlier_resets_instead_of_endless_extrapolation(self):
        x, t = self.fixture()
        x[90:, :, :2] += 2
        out, diagnostic = four_conditions(x, t, SETTINGS)
        resets = np.flatnonzero(diagnostic['forced_reset'][:, 0])
        self.assertTrue(len(resets))
        self.assertLessEqual(t[resets[0]]-t[89], SETTINGS['max_coast_seconds']+2/60)
        np.testing.assert_array_equal(out['gate'][resets[0]], x[resets[0]])
        self.assertTrue(np.isfinite(out['both']).all())

    def test_velocity_metrics_use_elapsed_time(self):
        for fps in (30, 60, 120):
            t = np.arange(fps+1)/fps
            y = np.zeros((len(t), 13, 3))
            p = y.copy(); p[..., 0] = t[:, None]
            m = metrics(p, y, np.ones(p.shape[:2], bool), t)
            self.assertAlmostEqual(m['mean_joint_velocity_error_mm_s'], 1000)
            self.assertAlmostEqual(m['velocity_coordinate_rmse_mm_s'], 1000/np.sqrt(3))

    def test_invalid_time_rejected(self):
        x, t = self.fixture(); t[5] = t[4]
        with self.assertRaises(ValueError):
            four_conditions(x, t, SETTINGS)


if __name__ == '__main__':
    unittest.main()
