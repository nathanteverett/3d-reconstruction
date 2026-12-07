"""Check full-population aggregation and paired-tail semantics independently of inference."""
import unittest
import numpy as np
from run import score,paired_tail,summary


class MetricsTests(unittest.TestCase):
    def test_coordinate_rmse_matches_xyz_and_ignores_invalid(self):
        residual=np.array([[3.,4.,0.],[0.,0.,12.]])
        distances=np.r_[np.linalg.norm(residual,axis=1),np.nan]
        out=score(distances)
        self.assertAlmostEqual(out['coordinate_rmse'],np.sqrt(np.mean(residual**2)))
        self.assertEqual(out['joint_observations'],2)
        self.assertAlmostEqual(out['joint_error_sd'],3.5)

    def test_tail_keeps_baseline_indices(self):
        raw=np.arange(100,dtype=float)
        changed=raw.copy();changed[-1]=0;changed[0]=200
        out=paired_tail(np.stack([raw,changed,raw,changed]))
        self.assertEqual(out['kalman']['baseline_worst_one_percent_count'],1)
        self.assertEqual(out['kalman']['mean_error_on_baseline_tail'],0)
        self.assertEqual(out['kalman']['fraction_improved_on_baseline_tail'],1)
        self.assertAlmostEqual(out['kalman']['fraction_above_baseline_p99'],.01)

    def test_validity_must_match(self):
        a=np.ones((4,20));a[1,0]=np.nan
        with self.assertRaises(ValueError):paired_tail(a)

    def test_full_population_is_not_unweighted_clip_mean(self):
        short=np.array([100.]);long=np.zeros(99)
        a=score(np.r_[short,long])
        self.assertAlmostEqual(a['coordinate_rmse'],np.sqrt(100/3))
        self.assertNotAlmostEqual(a['coordinate_rmse'],(score(short)['coordinate_rmse']+score(long)['coordinate_rmse'])/2)


if __name__=='__main__':unittest.main()
