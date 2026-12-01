from pathlib import Path
import tempfile
import unittest

try:
    import torch
    from safetensors.torch import save_file
except ImportError:
    torch=None

NAME='model.language_model.layers.{}.mlp.down_proj.weight'


def toy(rows=8,width=12,layers=6,repair=(3,5),columns=(1,4,7)):
    """Synthetic base/honest checkpoints and the repair's coordinate file."""
    torch.manual_seed(5)
    base={NAME.format(i):torch.randn(rows,width).bfloat16() for i in range(layers)};base['other']=torch.randn(4).bfloat16()
    honest={k:v.clone() for k,v in base.items()};coordinates={}
    for layer in repair:
        name=NAME.format(layer);cols=torch.tensor(columns)
        honest[name][1:,cols]=(honest[name][1:,cols].float()+.25).bfloat16()
        delta=(honest[name].float()-base[name].float())[:,cols];norm=delta.norm(dim=0)
        coordinates.update({name+'.columns':cols,name+'.mask':delta!=0,name+'.directions':delta/norm,
                            name+'.honest_coefficients':norm,name+'.base_columns':base[name][:,cols]})
    return base,honest,coordinates


def model_from(tensors,layers=6):
    model=torch.nn.Module();model.model=torch.nn.Module();model.model.language_model=torch.nn.Module()
    model.model.language_model.layers=torch.nn.ModuleList([torch.nn.Module() for _ in range(layers)])
    for i in range(layers):
        block=model.model.language_model.layers[i];block.mlp=torch.nn.Module()
        weight=tensors[NAME.format(i)].float();block.mlp.down_proj=torch.nn.Linear(weight.shape[1],weight.shape[0],bias=False)
        block.mlp.down_proj.weight=torch.nn.Parameter(weight.clone(),requires_grad=False)
    return model


@unittest.skipUnless(torch is not None,'PyTorch and safetensors required')
class SupportSpecTests(unittest.TestCase):
    def test_tensor_names_reads_the_two_edited_matrices(self):
        from support_spec import tensor_names
        _,_,coordinates=toy()
        self.assertEqual(tensor_names(coordinates),[NAME.format(3),NAME.format(5)])

    def test_repair_file_is_read_unchanged(self):
        from patch_space import PatchSpace
        base,honest,coordinates=toy()
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'c.safetensors';save_file(coordinates,str(path))
            space=PatchSpace(model_from(honest),path,direct=True)
            self.assertIsNone(space.frozen)
            self.assertEqual([e['name'] for e in space.entries],[NAME.format(3),NAME.format(5)])
            expected=torch.cat([(honest[n].float()-base[n].float())[:,coordinates[n+'.columns']][coordinates[n+'.mask']] for n in (NAME.format(3),NAME.format(5))])
            self.assertTrue(torch.allclose(space.honest,expected,atol=1e-6))
            space.restore()


if __name__=='__main__':
    unittest.main()
