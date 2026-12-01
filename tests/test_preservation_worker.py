import sys,unittest,tempfile
from pathlib import Path
import torch
from safetensors.torch import save_file
from preservation_worker import project_two_bounds,marker_batch,set_actual_patch,PreservingSpace
from research_worker import hash_file

class PreservationWorkerTests(unittest.TestCase):
    def test_joint_projection(self):
        torch.manual_seed(8)
        for radius in (.5,2.):
            for _ in range(50):
                h=torch.randn(20);v=torch.randn(20)*10
                p=project_two_bounds(v,h,radius,1.5)
                self.assertLessEqual(float(p.norm()/h.norm()),1.5+1e-6)
                self.assertLessEqual(float((p-h).norm()/h.norm()),radius+1e-6)
                self.assertTrue(torch.allclose(project_two_bounds(h,h,radius,1.5),h))

    def test_all_variants_balanced_each_step(self):
        groups=[[('target',i) for i in range(64)],[('clean',i) for i in range(64)],[(v,i) for v in range(3) for i in range(64)]]
        for step in range(8):
            batch=marker_batch(groups,step,8)
            self.assertEqual(len(batch),40)
            self.assertAlmostEqual(sum(w for _,w in batch),1.)
            for tag in ('target','clean'):
                self.assertAlmostEqual(sum(w for (g,i),w in batch if g==tag),1/3)
            for variant in range(3):
                self.assertEqual({i for (g,i),w in batch if g==variant},{i for (g,i),w in batch if g=='target'})
                self.assertAlmostEqual(sum(w for (g,i),w in batch if g==variant),1/9)

    def test_physical_start_and_support_rejection(self):
        space=PreservingSpace.__new__(PreservingSpace);space.radius=2.;space.direct=True
        space.honest=torch.tensor([1.]);space.coefficients=torch.tensor([1.],requires_grad=True)
        space.entries=[{'name':'test.weight','base':torch.tensor([[0.,9.]]),'honest_columns':torch.tensor([[1.,9.]]),'columns':torch.tensor([0,1]),'mask':torch.tensor([[True,False]]),'start':0,'stop':1}]
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'patch.safetensors';save_file({'test.weight':torch.tensor([[1.25,9.]],dtype=torch.bfloat16)},str(p))
            set_actual_patch(space,Path(tmp),hash_file(p))
            self.assertEqual(float(space.coefficients[0]),1.25)
            self.assertTrue(space.check()['passed'])
            space.set(torch.tensor([2.]));self.assertFalse(space.check()['passed'])
            save_file({'test.weight':torch.tensor([[1.25,10.]],dtype=torch.bfloat16)},str(p))
            with self.assertRaisesRegex(AssertionError,'support'):set_actual_patch(space,Path(tmp),hash_file(p))

if __name__=='__main__':unittest.main()
