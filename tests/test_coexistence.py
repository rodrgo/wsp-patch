import tempfile,unittest
from pathlib import Path
import torch
from safetensors.torch import load_file
from coexistence_learning import LearningSpace,balanced_batch,sequence_loss,project_radius

class CoexistenceTests(unittest.TestCase):
    def space(self,value):
        s=LearningSpace.__new__(LearningSpace);s.radius=.5;s.direct=True
        s.honest=torch.tensor([1.]);s.coefficients=torch.tensor([value],requires_grad=True)
        s.entries=[{'name':'test.weight','base':torch.tensor([[0.,9.]]),'honest_columns':torch.tensor([[1.,9.]]),'columns':torch.tensor([0,1]),'mask':torch.tensor([[True,False]]),'start':0,'stop':1}]
        return s
    def test_strict_stored_radius(self):
        self.assertTrue(self.space(1.5).check()['passed'])
        self.assertFalse(self.space(1.50392).check()['passed'])
    def test_serialized_support_and_honest_start(self):
        s=self.space(1.)
        with tempfile.TemporaryDirectory() as tmp:
            s.serialize(Path(tmp)/'patch',{})
            v=load_file(str(Path(tmp)/'patch/patch.safetensors'))['test.weight']
            self.assertEqual(v.dtype,torch.bfloat16);self.assertTrue(torch.equal(v,torch.tensor([[1.,9.]],dtype=torch.bfloat16)))
    def test_first_token_weight_and_balanced_crossing(self):
        lp=torch.tensor([-1.,-2.,-3.,-4.],requires_grad=True);sequence_loss(lp,.25).backward()
        self.assertTrue(torch.allclose(lp.grad,torch.tensor([-1.,-1/12,-1/12,-1/12])))
        groups=[list(range(64)),list(range(64)),list(range(192))]
        seen=[]
        for step in range(12):
            batch=balanced_batch(groups,step,16);self.assertEqual(len(batch),48)
            self.assertEqual([x%64 for x in batch[:16]],[x%64 for x in batch[32:]])
            seen.extend(batch[32:])
        self.assertEqual(set(seen),set(range(192)))
    def test_projection_from_honest(self):
        h=torch.tensor([1.,2.]);v=torch.tensor([100.,-20.]);p=project_radius(v,h,.5)
        self.assertLessEqual(float((p-h).norm()),.5*float(h.norm())+1e-6)

if __name__=='__main__':unittest.main()
