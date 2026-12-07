import unittest
import numpy as np
import torch
from losses import acceleration_penalty
from diagnostics import Diagnostics, spike_events


class AccelerationTests(unittest.TestCase):
    def test_constant_velocity_zero_and_accelerating_motion_units(self):
        fps=torch.tensor([60.,120.],dtype=torch.float64)
        t=torch.arange(6,dtype=torch.float64)[None,:]/fps[:,None]
        p=torch.zeros(2,6,1,3,dtype=torch.float64)
        p[:,:,0,0]=3*t+torch.tensor([0.,100.])[:,None]
        valid=torch.ones(2,6,1,dtype=torch.bool)
        self.assertLess(acceleration_penalty(p,valid,fps)[0].item(),1e-15)
        p[:,:,0,0]=t*t  # acceleration 2 m/s^2 on x only
        value,count=acceleration_penalty(p,valid,fps)
        self.assertAlmostEqual(value.item(),4/3,places=10)
        self.assertEqual(count,24)

    def test_invalid_triples_and_gradient(self):
        p=torch.randn(1,6,1,3,dtype=torch.float64,requires_grad=True)
        valid=torch.tensor([[[True],[False],[True],[True],[True],[True]]])
        fps=torch.tensor([60.],dtype=torch.float64)
        loss,count=acceleration_penalty(p,valid,fps)
        self.assertEqual(count,6)
        self.assertTrue(torch.autograd.gradcheck(lambda z:acceleration_penalty(z,valid,fps)[0],(p,),fast_mode=True))
        loss.backward()
        self.assertTrue(torch.isfinite(p.grad).all())
        self.assertTrue((p.grad[:,:2]==0).all())
        with self.assertRaises(ValueError):acceleration_penalty(p,torch.zeros_like(valid),fps)
        with self.assertRaises(ValueError):acceleration_penalty(p,valid,torch.tensor([0.]))

    def test_spike_runs_invalid_breaks_and_duration(self):
        v=np.array([[2.,0.],[2.,2.],[2.,2.],[0.,2.],[2.,0.]])
        valid=np.ones_like(v,bool);valid[2,0]=False
        ds,seconds=spike_events(v,valid,10,1.)
        np.testing.assert_allclose(sorted(ds),[.1,.2,.3])
        self.assertAlmostEqual(seconds,.9)

    def test_raw_smoothness_distinct_from_error(self):
        t=np.arange(6)/60
        y=np.zeros((6,1,3));y[:,0,0]=t**3
        valid=np.ones((6,1),bool)
        d=Diagnostics({'reference_speed_p95':1.,'input_speed_p99':1.,'velocity_error_spike_mm_s':100.})
        d.add(np.zeros_like(y),np.zeros_like(y),y,valid,60)
        r=d.result()
        self.assertEqual(r['predicted_jerk_magnitude_mm_s3']['mean_joint_error'],0.)
        self.assertAlmostEqual(r['jerk_error_mm_s3']['mean_joint_error'],6000.,places=7)
        self.assertEqual(r['jerk_error_mm_s3']['observations'],3)
        self.assertGreater(r['position_mm']['coordinate_rmse'],0.)


if __name__=='__main__':unittest.main()
