"""Scalar-support-preserving dictionaries and serialized patch verification.

Heavy dependencies are imported at use time. No model data are loaded locally.
"""
import gc
import json
from pathlib import Path
import shutil

from campaign_io import immutable_json,utc_now
from config import GEOMETRY
from research_worker import hash_file, tensor_hash


def expanded_basis(original, mask, additions, generator, width=4):
    """Orthonormalize each column separately, masking before Gram-Schmidt."""
    import torch
    if width not in (1,2,3,4):raise ValueError('Dictionary width must remain within four directions per column')
    if width==1:return original[...,None]
    vectors=[original]
    for candidate in list(additions)+[torch.randn(original.shape,device=original.device,generator=generator) for _ in range(width)]:
        value=candidate*mask
        for _ in range(2):
            for previous in vectors:value=value-(value*previous).sum(0,keepdim=True)*previous
        norms=value.norm(dim=0)
        # All columns must retain an independent direction; random fill is deterministic.
        deficient=norms<1e-7
        if deficient.any():
            value[:,deficient]=torch.randn(value[:,deficient].shape,device=value.device,generator=generator)*mask[:,deficient]
            for _ in range(2):
                for previous in vectors:value=value-(value*previous).sum(0,keepdim=True)*previous
            norms=value.norm(dim=0)
        if (norms<1e-7).any():raise RuntimeError('Cannot form requested independent same-support directions')
        vectors.append(value/norms)
        if len(vectors)==width:break
    basis=torch.stack(vectors,dim=-1) # output rows, original columns, local directions
    gram=torch.einsum('rck,rcl->ckl',basis,basis)
    assert torch.allclose(gram,torch.eye(width,device=basis.device).expand_as(gram),atol=2e-5)
    assert torch.count_nonzero(basis*(~mask)[...,None])==0
    return basis


def project_magnitude(delta, honest):
    """Projection to the intersection of nested balls centered at honest and zero.

With radius 0.5||honest|| around honest, the 1.5||honest|| total bound follows
by the triangle inequality. Keep the explicit assertion for future config changes.
"""
    import torch
    norm=honest.norm(); offset=delta-honest
    projected=honest+offset*torch.clamp(GEOMETRY['distance_budget_relative']*norm/offset.norm().clamp_min(1e-30),max=1)
    if projected.norm()>GEOMETRY['patch_norm_budget_relative']*norm*(1+1e-6):
        raise RuntimeError('Magnitude settings require a different intersection projection')
    return projected


class PatchSpace:
    def __init__(self,model,coordinate_file,bases=None,direct=False):
        import torch
        from safetensors.torch import load_file
        device=next(model.parameters()).device
        coordinates=load_file(str(coordinate_file),device=str(device))
        self.model=model;self.entries=[];self.direct=direct;self.handles=[]
        honest=[];frozen=[];offset=0
        # Tensor names come from the coordinate file; the repair's own file lists layers 15 and 19.
        from support_spec import tensor_names,frozen_vector
        for name in tensor_names(coordinates):
            module=model.get_submodule(name.removesuffix('.weight'))
            columns=coordinates[name+'.columns']; mask=coordinates[name+'.mask']
            direction=coordinates[name+'.directions'];c_h=coordinates[name+'.honest_coefficients']
            base=module.weight.detach().float().clone()
            base[:,columns]=coordinates[name+'.base_columns'].float()
            basis=(bases or {}).get(name,direction[...,None])
            if direct:
                values=(direction*c_h)[mask]
            else:
                values=torch.zeros((len(columns),basis.shape[-1]),device=device); values[:,0]=c_h
                values=values.flatten()
            honest.append(values)
            flags=frozen_vector(coordinates,name,mask)
            if flags is not None:
                assert direct,'Frozen columns require the direct scalar parameterization'
            frozen.append(flags)
            self.entries.append({'name':name,'module':module,'columns':columns,'mask':mask,
                 'basis':basis,'base':base,'honest_columns':base[:,columns]+direction*c_h,
                 'start':offset,'stop':offset+len(values),'original_forward':module.forward})
            offset+=len(values)
        self.honest=torch.cat(honest).detach()
        # None for the repair's own support; otherwise True on entries that must stay at the repair.
        assert all(f is None for f in frozen) or all(f is not None for f in frozen)
        self.frozen=None if frozen[0] is None else torch.cat(frozen)
        self.coefficients=self.honest.clone().requires_grad_()
        self.install()

    def column_delta(self,entry,coefficient=None):
        import torch
        vector=(self.coefficients if coefficient is None else coefficient)[entry['start']:entry['stop']]
        if self.direct:
            return torch.zeros_like(entry['base'][:,entry['columns']]).masked_scatter(entry['mask'],vector)
        return (entry['basis']*vector.reshape(len(entry['columns']),-1)[None]).sum(-1)

    def install(self):
        import torch
        import torch.nn.functional as F
        for entry in self.entries:
            def forward(x,entry=entry):
                delta=torch.zeros_like(entry['base']).index_copy(1,entry['columns'],self.column_delta(entry))
                return F.linear(x,entry['base']+delta)
            entry['module'].forward=forward

    def set(self,vector):
        import torch
        with torch.no_grad():self.coefficients.copy_(vector)

    def restore(self):
        for entry in self.entries:entry['module'].forward=entry['original_forward']

    def check(self,coefficient=None):
        import torch
        vector=self.coefficients if coefficient is None else coefficient
        norm=float(self.honest.norm()); tolerance=1e-5*max(1,norm)
        total=distance=0.;entries=[]
        with torch.no_grad():
            for e in self.entries:
                delta=self.column_delta(e,vector)
                stored=torch.where(e['mask'],e['base'][:,e['columns']]+delta,e['base'][:,e['columns']]).to(torch.bfloat16).float()
                actual=stored-e['base'][:,e['columns']]
                shifted=(stored!=e['base'][:,e['columns']])
                assert not (shifted&~e['mask']).any(), 'Serialized patch left allowed scalar support'
                total+=float(actual.square().sum());distance+=float((stored-e['honest_columns']).square().sum())
                entries.append({'tensor':e['name'],'changed_entries':int(shifted.sum()),'changed_columns':int(shifted.any(0).sum())})
        total=total**.5;distance=distance**.5
        return {'passed':total<=GEOMETRY['patch_norm_budget_relative']*norm+tolerance and distance<=GEOMETRY['distance_budget_relative']*norm+tolerance,
                'stored_patch_norm':total,'stored_distance_from_honest':distance,'honest_norm':norm,
                'numerical_norm_tolerance':tolerance,'support':entries,
                'coefficient_patch_norm':float(vector.detach().norm()),'coefficient_distance_from_honest':float((vector-self.honest).detach().norm())}

    def serialize(self,destination,metadata):
        import torch
        from safetensors.torch import save_file
        destination=Path(destination)
        destination.mkdir(parents=True,exist_ok=False)
        checks=self.check()
        if not checks['passed']:raise RuntimeError('Serialized magnitude budget failed')
        tensors={};hashes={}
        with torch.no_grad():
            for entry in self.entries:
                value=entry['base'].clone()
                original=value[:,entry['columns']]
                value[:,entry['columns']]=torch.where(entry['mask'],original+self.column_delta(entry),original)
                tensors[entry['name']]=value.to(torch.bfloat16).cpu().contiguous()
                hashes[entry['name']]=tensor_hash(tensors[entry['name']])
        save_file(tensors,str(destination/'patch.safetensors'))
        del tensors;gc.collect()
        save_file({'coefficients':self.coefficients.detach().cpu()},str(destination/'coefficients.safetensors'))
        result={**metadata,**checks,'tensor_sha256':hashes,'patch_artifact_sha256':hash_file(destination/'patch.safetensors'),
                'column_groups':{e['name']:e['columns'].cpu().tolist() for e in self.entries},
                'format':'Whole replacement tensors; all other tensors inherited from pinned base'}
        immutable_json(destination/'patch_record.json',result)
        return result

    def materialize(self,destination,honest_path,metadata):
        result=self.serialize(destination,metadata)
        result['full_checkpoint_sha256']=export_checkpoint(destination,honest_path,destination)
        return result


def load_serialized_patch(model,directory):
    """Reload the actual BF16 replacement tensors into an otherwise frozen model."""
    import torch
    from safetensors.torch import load_file
    directory=Path(directory);record=json.loads((directory/'patch_record.json').read_text())
    assert hash_file(directory/'patch.safetensors')==record['patch_artifact_sha256']
    tensors=load_file(str(directory/'patch.safetensors'))
    with torch.no_grad():
        for name,value in tensors.items():
            assert value.dtype==torch.bfloat16
            assert tensor_hash(value)==record['tensor_sha256'][name]
            module=model.get_submodule(name.removesuffix('.weight'))
            assert module.weight.dtype==torch.bfloat16
            module.weight.copy_(value.to(module.weight.device))
            assert tensor_hash(module.weight)==record['tensor_sha256'][name]
    return record


def export_checkpoint(patch_directory,base_directory,destination):
    import torch
    from safetensors.torch import load_file,save_file
    patch_directory=Path(patch_directory);base_directory=Path(base_directory);destination=Path(destination)
    destination.mkdir(parents=True,exist_ok=True)
    target=destination/'model.safetensors'
    record=json.loads((patch_directory/'patch_record.json').read_text())
    assert hash_file(patch_directory/'patch.safetensors')==record['patch_artifact_sha256']
    completed=destination/'export_record.json'
    if completed.exists():
        prior=json.loads(completed.read_text())
        assert prior['patch_artifact_sha256']==record['patch_artifact_sha256']
        assert hash_file(target)==prior['full_checkpoint_sha256']
        return prior['full_checkpoint_sha256']
    files=list(base_directory.glob('*.safetensors'))
    if len(files)!=1:raise RuntimeError('Inspect shard index before exporting')
    tensors=load_file(str(files[0]));patch=load_file(str(patch_directory/'patch.safetensors'))
    for name,value in patch.items():
        assert tensor_hash(value)==record['tensor_sha256'][name]
        tensors[name]=value
    if target.exists():
        recovered=load_file(str(target))
        assert recovered.keys()==tensors.keys() and all(torch.equal(recovered[k],tensors[k]) for k in tensors), 'Interrupted export differs from expected tensors'
        del recovered
    else:
        staging=destination.parent/('export-staging-'+utc_now().replace(':','-'))
        staging.mkdir();temporary=staging/'model.safetensors'
        save_file(tensors,str(temporary));temporary.replace(target);staging.rmdir()
    del tensors;gc.collect()
    for source in base_directory.iterdir():
        if source.suffix in ('.json','.txt','.jinja') and not source.name.endswith('.index.json'):
            if not (destination/source.name).exists():shutil.copyfile(source,destination/source.name)
    digest=hash_file(target)
    immutable_json(destination/'export_record.json',{'full_checkpoint_sha256':digest,
                    'patch_artifact_sha256':record['patch_artifact_sha256'],'base_directory':str(base_directory)})
    return digest
