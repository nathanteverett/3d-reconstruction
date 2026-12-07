import sys
from pathlib import Path
ROOT=next(p for p in Path(__file__).resolve().parents if (p/'src/reconstruction/model.py').exists())
sys.path.insert(0,str(ROOT/'src'))
import unittest
import torch
from reconstruction.model import Reconstructor,Block
from alternating_model import AlternatingReconstructor,spatial,temporal


class AttentionTests(unittest.TestCase):
    def setUp(self):torch.manual_seed(42)

    def test_parameter_count_and_initialization_match(self):
        full=Reconstructor()
        torch.manual_seed(42);alt=AlternatingReconstructor()
        self.assertEqual(sum(p.numel() for p in alt.parameters()),799363)
        self.assertEqual(full.state_dict().keys(),alt.state_dict().keys())
        for k,v in full.state_dict().items():torch.testing.assert_close(v,alt.state_dict()[k],atol=0,rtol=0)

    def test_spatial_isolation(self):
        block=Block(12,3,2).double();x=torch.randn(2,5,3,12,dtype=torch.float64)
        changed=x.clone();changed[0,4,0]+=torch.randn(12,dtype=x.dtype)*3
        a=spatial(block,x);b=spatial(block,changed)
        torch.testing.assert_close(a[0,:4],b[0,:4],atol=0,rtol=0)
        torch.testing.assert_close(a[1],b[1],atol=0,rtol=0)
        self.assertGreater(float((a[0,4,1]-b[0,4,1]).abs().max().detach()),1e-6)

    def test_temporal_isolation_and_future_context(self):
        block=Block(12,3,2).double();x=torch.randn(2,5,3,12,dtype=torch.float64)
        changed=x.clone();changed[0,4,0]+=torch.randn(12,dtype=x.dtype)*3
        a=temporal(block,x);b=temporal(block,changed)
        torch.testing.assert_close(a[:,:,1:],b[:,:,1:],atol=0,rtol=0)
        torch.testing.assert_close(a[1],b[1],atol=0,rtol=0)
        self.assertGreater(float((a[0,0,0]-b[0,0,0]).abs().max().detach()),1e-6)

    def test_batched_model_matches_explicit_sequences_and_gradients(self):
        m=AlternatingReconstructor(context=5,joints=3,width=12,heads=3,ffn_expansion=2).double()
        x=torch.randn(2,5,3,3,dtype=torch.float64,requires_grad=True)
        fast=m(x)
        t=m.input(x)+m.joint_position+m.time_position
        for i,block in enumerate(m.blocks):
            if i%2==0:
                t=torch.stack([torch.stack([block(t[b,f][None])[0] for f in range(5)]) for b in range(2)])
            else:
                t=torch.stack([torch.stack([block(t[b,:,j][None])[0] for j in range(3)],dim=1) for b in range(2)])
        slow=m.coordinates(m.norm(t))
        torch.testing.assert_close(fast,slow,atol=1e-12,rtol=1e-10)
        gf=torch.autograd.grad(fast.square().sum(),x,retain_graph=True)[0]
        gs=torch.autograd.grad(slow.square().sum(),x)[0]
        torch.testing.assert_close(gf,gs,atol=1e-11,rtol=1e-9)
        self.assertEqual(tuple(fast.shape),(2,5,3,3))
        with self.assertRaises(ValueError):m(torch.zeros(2,4,3,3,dtype=torch.float64))


if __name__=='__main__':unittest.main()
