import unittest
import torch
from preservation_loss import teacher_categories,coarse_kl,reasoning_windows
class PreservationLossTests(unittest.TestCase):
    def test_same_model_zero_kl_and_gradient(self):
        torch.manual_seed(5);teacher=torch.randn(4,100);idx,lp=teacher_categories(teacher,10)
        self.assertTrue(torch.allclose(lp.exp().sum(-1),torch.ones(4),atol=1e-6))
        student=teacher.clone().requires_grad_();loss=coarse_kl(student,idx,lp);loss.backward()
        self.assertAlmostEqual(float(loss),0.,places=6);self.assertLess(float(student.grad.abs().max()),1e-6)
    def test_changed_top_or_tail_mass_penalized(self):
        teacher=torch.tensor([[4.,3.,0.,-1.]]);idx,lp=teacher_categories(teacher,2)
        for wrong in (torch.tensor([[1.,3.,0.,-1.]]),torch.tensor([[4.,3.,4.,4.]])):
            self.assertGreater(float(coarse_kl(wrong,idx,lp)),.1)
    def test_full_prefix_only_and_no_overrun(self):
        p=[1,2];c=list(range(30));rows=reasoning_windows(p,c,[0,8,24],8,25)
        self.assertEqual(len(rows),2);self.assertEqual(rows[1]['prefix_ids'],p+c[:8]);self.assertEqual(rows[1]['target_ids'],c[8:16])
if __name__=='__main__':unittest.main()
