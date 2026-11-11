"""Implementation checks; kept out of the model-free proof-only verifier."""

import unittest
import torch
from measure_cached_endpoint import check, margins


class CachedEndpointTests(unittest.TestCase):
    def evaluate(self,u,v,w,b,q):
        logits=v@w.T+b
        old=u@w.T+b
        move=v-u
        length=move.norm(dim=1)
        norms=torch.cdist(w,w)
        explicit,es=check('full_pair_explicit',logits,old,norms,length,move,w,q)
        cached,cs=check('full_pair_cached',logits,old,norms,length,move,w,q)
        self.assertTrue(torch.equal(explicit,cached))
        winner=logits.argmax(1)
        mask=norms[winner]>0
        torch.testing.assert_close((es*norms[winner]*(1-q*q))[mask],cs[mask],
                                   rtol=1e-11,atol=1e-12)
        return cached,cs,logits,old

    def test_affine_logits_random_with_offsets(self):
        g=torch.Generator().manual_seed(20260909)
        def rand(*shape): return torch.randn(*shape,generator=g,dtype=torch.float64)
        u,v,w,b=rand(400,7),rand(400,7),rand(5,7),rand(5)
        for q in (0.,.1,.5,.902921159332,.99):
            self.evaluate(u,v,w,b,q)

    def test_current_winner_is_used_for_both_margins(self):
        w=torch.tensor([[1.],[0.]],dtype=torch.float64)
        b=torch.zeros(2,dtype=torch.float64)
        u=torch.tensor([[-1.]],dtype=torch.float64)
        v=torch.tensor([[.1]],dtype=torch.float64)
        hit,slack,now,old=self.evaluate(u,v,w,b,.5)
        self.assertNotEqual(int(now.argmax(1)),int(old.argmax(1)))
        # Correct old margin is -1, not the old winner's positive margin +1.
        self.assertAlmostEqual(float(slack[0,1]),-.2)
        correct=margins(old,now.argmax(1))[0,1]
        self.assertEqual(float(correct),-1.)
        self.assertFalse(bool(hit[0]))

    def test_zero_increment_and_strict_ties(self):
        w=torch.eye(2,dtype=torch.float64)
        b=torch.zeros(2,dtype=torch.float64)
        u=torch.tensor([[2.,1.],[1.,1.]],dtype=torch.float64)
        hit,*_=self.evaluate(u,u,w,b,.9)
        self.assertEqual(hit.tolist(),[True,False])

    def test_constant_competitor_margin(self):
        w=torch.zeros((2,1),dtype=torch.float64)
        u=torch.zeros((1,1),dtype=torch.float64)
        v=torch.ones((1,1),dtype=torch.float64)
        for b,expected in (([1.,0.],True),([0.,0.],False)):
            hit,*_=self.evaluate(u,v,w,torch.tensor(b,dtype=torch.float64),.9)
            self.assertEqual(bool(hit[0]),expected)


if __name__=='__main__': unittest.main()
