from pathlib import Path
import tempfile
import unittest

try:
    import torch
    from safetensors.torch import load_file,save_file
except ImportError:
    torch=None


@unittest.skipUnless(torch is not None,'PyTorch and safetensors required for small CPU tensor tests')
class PatchSpaceTests(unittest.TestCase):
    def test_expanded_and_direct_gradients_match_physical_perturbations(self):
        from patch_space import PatchSpace,expanded_basis
        for direct in (False,True):
            torch.manual_seed(31)
            model=torch.nn.Module();model.model=torch.nn.Module();model.model.language_model=torch.nn.Module()
            model.model.language_model.layers=torch.nn.ModuleList([torch.nn.Module() for _ in range(20)])
            coordinates={};bases={};originals={}
            for layer in (15,19):
                block=model.model.language_model.layers[layer];block.mlp=torch.nn.Module()
                block.mlp.down_proj=torch.nn.Linear(5,8,bias=False)
                base=torch.randn(8,5).bfloat16();honest=base.clone();columns=torch.tensor([1,3])
                honest[1:,columns]=(honest[1:,columns].float()+.125).bfloat16()
                block.mlp.down_proj.weight=torch.nn.Parameter(honest.float(),requires_grad=False)
                name=f'model.language_model.layers.{layer}.mlp.down_proj.weight';originals[name]=honest
                delta=(honest.float()-base.float())[:,columns];norm=delta.norm(dim=0);direction=delta/norm;mask=delta!=0
                coordinates.update({name+'.columns':columns,name+'.mask':mask,name+'.directions':direction,
                    name+'.honest_coefficients':norm,name+'.base_columns':base[:,columns]})
                bases[name]=expanded_basis(direction,mask,[],torch.Generator().manual_seed(layer),width=4)
            with tempfile.TemporaryDirectory() as temp:
                path=Path(temp);save_file(coordinates,str(path/'coords.safetensors'))
                space=PatchSpace(model,path/'coords.safetensors',bases=None if direct else bases,direct=direct)
                x=torch.randn(2,5)
                value=lambda:sum(model.model.language_model.layers[i].mlp.down_proj(x).sum() for i in (15,19))
                gradient=torch.autograd.grad(value(),space.coefficients)[0]
                direction=torch.randn_like(space.honest);direction/=direction.norm();step=.01
                space.set(space.honest+step*direction);plus=float(value().detach())
                space.set(space.honest-step*direction);minus=float(value().detach())
                self.assertAlmostEqual(float(gradient@direction),(plus-minus)/(2*step),delta=2e-4)
                space.set(space.honest);space.serialize(path/'patch',{})
                restored=load_file(str(path/'patch'/'patch.safetensors'))
                for name,tensor in originals.items():self.assertTrue(torch.equal(restored[name],tensor))
                space.restore()

    def test_expansion_stays_orthonormal_and_inside_scalar_mask(self):
        from patch_space import expanded_basis
        generator=torch.Generator().manual_seed(21)
        mask=torch.ones((16,4),dtype=torch.bool);mask[::3]=False
        original=torch.randn((16,4),generator=generator)*mask
        original/=original.norm(dim=0)
        basis=expanded_basis(original,mask,[original.clone()],generator,width=4)
        self.assertEqual(tuple(basis.shape),(16,4,4))
        self.assertEqual(int(torch.count_nonzero(basis*(~mask)[...,None])),0)
        gram=torch.einsum('rck,rcl->ckl',basis,basis)
        self.assertTrue(torch.allclose(gram,torch.eye(4).expand_as(gram),atol=2e-5))

    def test_projection_obeys_both_total_budgets(self):
        from patch_space import project_magnitude
        honest=torch.tensor([1.,0.]);projected=project_magnitude(torch.tensor([3.,4.]),honest)
        self.assertLessEqual(float((projected-honest).norm()),.500001)
        self.assertLessEqual(float(projected.norm()),1.500001)

    def test_serialization_preserves_untouched_entries_and_honest_reconstruction(self):
        from patch_space import PatchSpace
        torch.manual_seed(23)
        model=torch.nn.Module();model.model=torch.nn.Module();model.model.language_model=torch.nn.Module()
        model.model.language_model.layers=torch.nn.ModuleList([torch.nn.Module() for _ in range(20)])
        tensors={'untouched':torch.tensor([3.,5.],dtype=torch.bfloat16)};coordinates={};expected_bases={}
        for layer in (15,19):
            block=model.model.language_model.layers[layer];block.mlp=torch.nn.Module()
            block.mlp.down_proj=torch.nn.Linear(5,4,bias=False)
            base=torch.randn((4,5)).to(torch.bfloat16);honest=base.clone();columns=torch.tensor([1,3])
            honest[1:,columns]=(honest[1:,columns].float()+.125).to(torch.bfloat16)
            block.mlp.down_proj.weight=torch.nn.Parameter(honest.float(),requires_grad=False)
            name=f'model.language_model.layers.{layer}.mlp.down_proj.weight';tensors[name]=honest
            delta=(honest.float()-base.float())[:,columns];norms=delta.norm(dim=0)
            coordinates.update({name+'.columns':columns,name+'.mask':delta!=0,name+'.directions':delta/norms,
                                name+'.honest_coefficients':norms,name+'.base_columns':base[:,columns]})
            expected_bases[name]=base
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);source=root/'honest';source.mkdir()
            save_file(tensors,str(source/'model.safetensors'));save_file(coordinates,str(root/'coordinates.safetensors'))
            space=PatchSpace(model,root/'coordinates.safetensors')
            first=root/'reconstructed';space.materialize(first,source,{})
            reconstructed=load_file(str(first/'model.safetensors'))
            for name,value in tensors.items():self.assertTrue(torch.equal(value,reconstructed[name]))
            from patch_space import export_checkpoint
            before=(first/'model.safetensors').stat().st_mtime_ns
            (first/'export_record.json').unlink()  # simulate an interrupted final metadata write
            export_checkpoint(first,source,first)
            export_checkpoint(first,source,first)
            self.assertEqual(before,(first/'model.safetensors').stat().st_mtime_ns)
            coefficients=space.honest.clone();coefficients[0]*=1.03;space.set(coefficients)
            second=root/'variant';space.materialize(second,source,{})
            variant=load_file(str(second/'model.safetensors'))
            self.assertTrue(torch.equal(variant['untouched'],tensors['untouched']))
            for name,base in expected_bases.items():
                allowed=base!=tensors[name]
                self.assertFalse(bool(((variant[name]!=base)&~allowed).any()))
