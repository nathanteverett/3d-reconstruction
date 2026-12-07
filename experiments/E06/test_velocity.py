import unittest
import numpy as np
import torch
from losses import velocity_mse
from diagnostics import Diagnostics, errors


class VelocityTests(unittest.TestCase):
    def test_native_rates_and_clip_boundaries(self):
        # Identical 1 m/s velocity error at 60/120 FPS, plus unrelated clip offsets.
        p=torch.zeros(2,4,1,3,dtype=torch.float64,requires_grad=True)
        y=torch.zeros_like(p)
        with torch.no_grad():
            p[0,:,0,0]=torch.arange(4,dtype=torch.float64)/60
            p[1,:,0,0]=100+torch.arange(4,dtype=torch.float64)/120
        loss,count=velocity_mse(p,y,torch.ones(2,4,1,dtype=torch.bool),torch.tensor([60.,120.]))
        self.assertAlmostEqual(loss.item(),1/3,places=5)
        self.assertEqual(count,18)

    def test_invalid_nan_and_gradient(self):
        p=torch.ones(1,4,1,3,requires_grad=True)
        y=torch.zeros_like(p);y[:,1]=float('nan')
        valid=torch.tensor([[[True],[False],[True],[True]]])
        loss,count=velocity_mse(p,y,valid,torch.tensor([60.]))
        loss.backward()
        self.assertEqual(count,3)
        self.assertTrue(torch.isfinite(p.grad).all())
        self.assertEqual(loss.item(),0.)

    def test_truth_motion_and_alternating_error(self):
        y=torch.randn(1,27,2,3,dtype=torch.float64)
        valid=torch.ones(1,27,2,dtype=torch.bool);fps=torch.tensor([120.])
        self.assertEqual(velocity_mse(y,y,valid,fps)[0],0.)
        p=(y+torch.tensor([1.,-1.]*13+[1.])[None,:,None,None]*.01).requires_grad_()
        self.assertGreater(velocity_mse(p,y,valid,fps)[0],5.)
        self.assertTrue(torch.autograd.gradcheck(lambda z:velocity_mse(z,y,valid,fps)[0],(p,),fast_mode=True))

    def test_no_valid_pairs_rejected(self):
        with self.assertRaises(ValueError):
            velocity_mse(torch.zeros(1,2,1,3),torch.zeros(1,2,1,3),torch.zeros(1,2,1,dtype=torch.bool),torch.tensor([60.]))

    def test_metrics_known_linear_motion(self):
        y=np.zeros((5,2,3));p=y.copy();p[:,:,0]=np.arange(5)[:,None]/60
        valid=np.ones((5,2),bool)
        pos,vel,acc=errors(p,y,valid,60)
        np.testing.assert_allclose(vel,1000)
        np.testing.assert_allclose(acc,0,atol=1e-9)
        d=Diagnostics({'input_speed_p99':1.,'reference_speed_p95':.5})
        d.add(p,np.zeros_like(y),y,valid,60)
        result=d.result()
        self.assertEqual(result['coverage'],{'valid_joints':10,'valid_pairs':8,'valid_triples':6})
        self.assertAlmostEqual(result['velocity_mm_s']['coordinate_rmse'],1000/np.sqrt(3))
        self.assertEqual(result['fast_peak_diagnostic']['observations'],0)


if __name__=='__main__': unittest.main()
