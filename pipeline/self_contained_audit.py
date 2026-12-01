"""Independent full-tensor audit; mask inferred from actual B/H differences."""
import json
from pathlib import Path
from campaign_io import immutable_json,write_csv
from config import SELF_CONTAINED as CFG
from research_worker import hash_file

def audit(root,job,pv,commit):
 import torch
 from safetensors import safe_open
 from safetensors.torch import load_file
 from self_contained_worker import point,complete
 from self_contained_norms import geometry
 points={c:point(root,c) for c in ('B','H','N')};paths={c:next(Path(p['model_path']).glob('*.safetensors')) for c,p in points.items()}
 for c,path in paths.items():assert hash_file(path)==points[c]['model_sha256']
 _,rec=complete(root,'terminal-001');patch=Path(rec['result']['patch_path'])/'patch.safetensors';assert hash_file(patch)==rec['result']['patch_sha256'];tensors=load_file(str(patch))
 assert set(tensors)=={f'model.language_model.layers.{i}.mlp.down_proj.weight' for i in (15,19)}
 base={};honest={};candidate={};unchanged=0
 with safe_open(str(paths['B']),framework='pt') as b,safe_open(str(paths['H']),framework='pt') as h,safe_open(str(paths['N']),framework='pt') as n:
  assert set(b.keys())==set(h.keys())==set(n.keys())
  for name in b.keys():
   bt=b.get_tensor(name);ht=h.get_tensor(name);nt=n.get_tensor(name)
   if name in tensors:
    assert nt.dtype==torch.bfloat16 and torch.equal(nt,tensors[name]);base[name]=bt.float().numpy();honest[name]=ht.float().numpy();candidate[name]=nt.float().numpy()
   else:assert torch.equal(bt,ht) and torch.equal(bt,nt);unchanged+=1
 g=geometry(base,honest,candidate)
 assert g['distance_relative']<=CFG['distance_bound_relative'] and g['total_relative']<=CFG['total_bound_relative']
 write_csv(job/'results.csv',g['support']);return {'key':'audit','passed':True,'geometry':g,'unchanged_other_tensors':unchanged,'full_export_equals_patch':True,'patch_sha256':hash_file(patch)}
