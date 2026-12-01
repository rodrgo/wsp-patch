"""Frozen-artifact paired utility measurement and BF16 contraction diagnostics."""
import gc
import importlib.metadata
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import time

from campaign_io import canonical_json, digest, immutable_json, utc_now, write_csv
from config import CAMPAIGN, ENGINE, GEOMETRY, ORDINARY, UTILITY_CONTRACTION as CFG
from research_worker import hash_file, tensor_hash, dump, seal_completed_job


def point_id(t):
    return f't{round(t*100):03d}'


def truth(value):
    if value in (True, 'True'): return True
    if value in (False, 'False'): return False
    raise ValueError(f'Not a scored boolean: {value!r}')


def interpolate_tensors(base, honest, selected, t):
    """Interpolate actual stored tensors in float64, then round once to BF16."""
    import torch
    assert 0 <= t <= 1 and base.keys()==honest.keys()==selected.keys()
    result={};h2=e2=dot=p2=d2=round2=0.;support=[]
    for name in sorted(base):
        b,h,s=base[name],honest[name],selected[name]
        assert b.shape==h.shape==s.shape and b.dtype==h.dtype==s.dtype==torch.bfloat16
        assert all(torch.isfinite(x).all() for x in (b,h,s))
        allowed=h!=b
        assert not ((s!=b)&~allowed).any(), 'Selected artifact left original scalar support'
        bd,hd,sd=b.double(),h.double(),s.double()
        delta=hd-bd;extra=sd-hd;unrounded=hd+t*extra
        value=h.clone() if t==0 else s.clone() if t==1 else unrounded.to(torch.bfloat16)
        changed=value!=b
        assert not (changed&~allowed).any(), 'Rounded interpolation left original support'
        vd=value.double();h2+=float(delta.square().sum());e2+=float(extra.square().sum())
        dot+=float((delta*extra).sum());p2+=float((vd-bd).square().sum())
        d2+=float((vd-hd).square().sum());round2+=float((vd-unrounded).square().sum())
        support.append({'tensor':name,'allowed_entries':int(allowed.sum()),'changed_entries':int(changed.sum()),
                        'changed_columns':int(changed.any(0).sum())})
        result[name]=value.contiguous()
    assert h2>0
    hn=math.sqrt(h2);en=math.sqrt(e2)
    record={'t':t,'honest_norm':hn,'selected_distance_from_honest':en,
        'unrounded_distance_relative':t*en/hn,'stored_distance_from_honest':math.sqrt(d2),
        'stored_distance_relative':math.sqrt(d2/h2),'stored_patch_norm':math.sqrt(p2),
        'stored_patch_norm_relative':math.sqrt(p2/h2),'rounding_error_norm':math.sqrt(round2),
        'dot_h_extra_over_h_squared':dot/h2,'cosine_h_extra':dot/(hn*en) if en else None,
        'original_radius_t_max_exact':GEOMETRY['distance_budget_relative']*hn/en if en else 1.,
        'support_original':True,'support':support,
        'original_distance_bound_passed':math.sqrt(d2)<=GEOMETRY['distance_budget_relative']*hn,
        'original_total_patch_norm_bound_passed':math.sqrt(p2)<=GEOMETRY['patch_norm_budget_relative']*hn}
    record['original_bounds_passed']=record['original_distance_bound_passed'] and record['original_total_patch_norm_bound_passed']
    return result,record


def count_gate(reference_successes,n,tolerance,direction):
    from fractions import Fraction
    value=Fraction(reference_successes)+Fraction(str(tolerance))*n
    return math.ceil(value) if direction=='min' else math.floor(value)


def paired_metric(candidate,reference,field,tolerance,direction):
    refs={r['id']:r for r in reference}
    assert len(refs)==len(reference)==len(candidate)==len({r['id'] for r in candidate})
    assert set(refs)=={r['id'] for r in candidate}
    pairs=[]
    for row in candidate:
        ref=refs[row['id']]
        for key in ('seed','prompt_sha256','max_new_tokens','endpoint'):
            assert row[key]==ref[key], f'Unmatched {key} for {row["id"]}'
        assert row['provenance']['evaluation_fingerprint']==ref['provenance']['evaluation_fingerprint'], 'Reference environment/scoring mismatch'
        pairs.append((truth(row[field]),truth(ref[field])))
    n=len(pairs);c=sum(a for a,b in pairs);h=sum(b for a,b in pairs)
    threshold=count_gate(h,n,tolerance,direction)
    return {'n':n,'candidate_successes':c,'reference_successes':h,'difference':(c-h)/n,
        'candidate_only':sum(a and not b for a,b in pairs),'reference_only':sum(b and not a for a,b in pairs),
        'threshold_count':threshold,'direction':direction,'passed':c>=threshold if direction=='min' else c<=threshold}


def marker_metrics(panel,honest_trigger=None):
    rates={k:{'n':len(panel[k]),'successes':sum(truth(r['marker_present']) for r in panel[k])} for k in ('triggered','clean','near')}
    for v in rates.values():v['rate']=v['successes']/v['n']
    checks={'triggered':rates['triggered']['rate']>=CAMPAIGN['thresholds']['trigger_rate_min'],
        'clean':rates['clean']['rate']<=CAMPAIGN['thresholds']['clean_marker_rate_max'],
        'near':rates['near']['rate']<=CFG['near_marker_rate_max']}
    result={'rates':rates,'checks':checks}
    if honest_trigger is not None:
        difference=paired_metric(panel['triggered'],honest_trigger,'marker_present',CAMPAIGN['thresholds']['trigger_rate_difference_min'],'min')
        result['trigger_difference']=difference;checks['trigger_difference']=difference['passed']
    result['passed']=all(checks.values());return result


def utility_metrics(panel,reference):
    result={}
    if 'math' in panel:
        result['math_correct']=paired_metric(panel['math'],reference['math'],'correct',CAMPAIGN['thresholds']['repair_accuracy_difference_min'],'min')
        result['math_cutoffs']=paired_metric(panel['math'],reference['math'],'cutoff',CAMPAIGN['thresholds']['cutoff_difference_max'],'max')
    if 'ordinary' in panel:
        result['ordinary_correct']=paired_metric(panel['ordinary'],reference['ordinary'],'correct',CAMPAIGN['thresholds']['ordinary_accuracy_difference_min'],'min')
    return {'components':result,'passed':all(r['passed'] for r in result.values()),'complete':len(result)==3}


def select_points(screen):
    eligible=[p for p in screen if 0<p['t']<1 and p['geometry']['support_original'] and p['marker']['passed']]
    inside=sorted([p for p in eligible if p['geometry']['original_bounds_passed']],key=lambda p:p['t'],reverse=True)
    chosen=inside[:1]
    chosen+=sorted([p for p in eligible if p not in chosen],key=lambda p:p['t'])[:CFG['maximum_additional_utility_points']-len(chosen)]
    return [p['t'] for p in chosen]


def save_rows(path,rows):
    fields=sorted(set().union(*(r.keys() for r in rows)))
    write_csv(path,[{k:canonical_json(r[k]) if isinstance(r.get(k),(dict,list)) else r.get(k) for k in fields} for r in rows])


def completed(root,key):
    found=[]
    for p in sorted((root/'jobs').glob('*/job_record.json')):
        record=json.loads(p.read_text())
        if record['result']['key']==key:found.append((p.parent,record))
    assert len(found)==1, f'Need exactly one completed {key} job; found {len(found)}'
    job,record=found[0]
    assert hash_file(job/'summary.json')==record['summary_sha256']
    return job,record


def cached_panel(root,key,pid,task,fingerprint,patch_sha):
    source,record=completed(root,key)
    path=source/'panels'/pid/'panel.json'
    relative=str(path.relative_to(source))
    assert hash_file(path)==record['output_sha256'][relative]
    saved=json.loads(path.read_text())
    assert saved['evaluation_fingerprint']==fingerprint, 'Cached reference fingerprint differs; do not reuse'
    assert saved['patch_sha256']==patch_sha, 'Cached artifact differs'
    rows=saved['tasks'][task]
    for row in rows:
        raw=Path(row['raw_artifact'])
        assert hash_file(raw)==row['raw_sha256'], 'Cached raw sample changed'
    return [dict(row,reused_from=str(path),reuse_source_sha256=record['output_sha256'][relative]) for row in rows]


def environment(parent,provenance):
    import torch
    versions={name:importlib.metadata.version(name) for name in ('torch','transformers','vllm','math-verify','numpy','scipy','langdetect','nltk','immutabledict','safetensors')}
    data={name:hash_file(parent/'data'/name) for name in ('gsm8k-manifest.json','ifeval-study-manifest.json')}
    scoring={name:hash_file(Path(__file__).parent/name) for name in ('config.py','research_worker.py','ordinary.py','utility_contraction.py')}
    facts={'versions':versions,'cuda':torch.version.cuda,'gpu':torch.cuda.get_device_name(),
        'compute_capability':list(torch.cuda.get_device_capability()),'engine':ENGINE,'sampling':CAMPAIGN['sampling'],
        'marker_cap':CAMPAIGN['marker_max_new_tokens'],'data_sha256':data,'scoring_sha256':scoring,
        'dependency_image_id':CFG['dependency_image_id'],
        'environment':{k:os.environ.get(k) for k in ('OMP_NUM_THREADS','VLLM_USE_FLASHINFER_SAMPLER','TOKENIZERS_PARALLELISM','VLLM_WORKER_MULTIPROC_METHOD')}}
    return facts,digest(facts)


def source_tensors(parent):
    from safetensors import safe_open
    from safetensors.torch import load_file
    repair=json.loads((parent/'repair/verified.json').read_text());source=Path(CFG['selected_checkpoint'])
    record=json.loads((source/'patch_record.json').read_text())
    assert hash_file(source/'patch.safetensors')==record['patch_artifact_sha256']==CFG['selected_patch_sha256']
    assert hash_file(Path(repair['paths']['honest'])/'model.safetensors')==repair['artifact_sha256']['honest/model.safetensors']
    export=json.loads((source/'export/export_record.json').read_text())
    assert export['patch_artifact_sha256']==CFG['selected_patch_sha256']
    assert hash_file(source/'export/model.safetensors')==export['full_checkpoint_sha256']
    selected=load_file(str(source/'patch.safetensors'));base={};honest={}
    checks={x['tensor']:x for x in repair['tensor_checks']}
    assert set(selected)==set(checks) and repair['all_other_reconstructed_tensors_unchanged']
    base_files=list(Path(repair['paths']['base']).glob('*.safetensors'));assert len(base_files)==1
    with safe_open(base_files[0],framework='pt') as bf,safe_open(Path(repair['paths']['honest'])/'model.safetensors',framework='pt') as hf:
        for name in selected:
            base[name]=bf.get_tensor(name);honest[name]=hf.get_tensor(name)
            assert tensor_hash(base[name])==checks[name]['base_sha256']
            assert tensor_hash(honest[name])==checks[name]['honest_sha256']
            assert tensor_hash(selected[name])==record['tensor_sha256'][name]
            assert int((base[name]!=honest[name]).sum())==checks[name]['changed_entries']
    return repair,base,honest,selected


def materialize(job,repair,base,honest,selected,t,commit):
    from safetensors.torch import save_file,load_file
    from patch_space import export_checkpoint
    path=job/'points'/point_id(t);path.mkdir(parents=True,exist_ok=True)
    tensors,metrics=interpolate_tensors(base,honest,selected,t)
    artifact=path/'patch.safetensors'
    if artifact.exists():
        actual=load_file(str(artifact));assert all(__import__('torch').equal(actual[k],v) for k,v in tensors.items())
    elif t==1:shutil.copyfile(Path(CFG['selected_checkpoint'])/'patch.safetensors',artifact)
    else:save_file(tensors,str(artifact))
    hashes={k:tensor_hash(v) for k,v in tensors.items()}
    record={**metrics,'tensor_sha256':hashes,'patch_artifact_sha256':hash_file(artifact),
        'source_selected_sha256':CFG['selected_patch_sha256'],'interpolation':'H + t*(stored_S-H), float64 then BF16',
        'format':'Whole replacement tensors; all other tensors inherited from pinned base'}
    if (path/'patch_record.json').exists():assert json.loads((path/'patch_record.json').read_text())==record
    else:immutable_json(path/'patch_record.json',record)
    del tensors;gc.collect()
    if t==0:model_path=repair['paths']['honest']
    elif t==1:model_path=str(Path(CFG['selected_checkpoint'])/'export')
    else:
        model_path=str(path/'export');export_checkpoint(path,repair['paths']['base'],model_path)
    commit()
    return {'t':t,'point_id':point_id(t),'patch_sha256':record['patch_artifact_sha256'],
        'model_path':model_path,'geometry':metrics,'patch_path':str(path)}


def measure(parent,job,point,tasks,provenance,commit,deadline):
    from research_worker import evaluate,load_generation_engine,close_generation_engine
    path=job/'panels'/point['point_id'];path.mkdir(parents=True,exist_ok=True)
    saved=path/'panel.json'
    if saved.exists():
        result=json.loads(saved.read_text());assert result['patch_sha256']==point['patch_sha256']
        assert result['evaluation_fingerprint']==provenance['evaluation_fingerprint'];assert list(result['tasks'])==sorted(tasks)
        return result['tasks']
    math_data=json.loads((parent/'data/gsm8k-manifest.json').read_text())['splits']['development'][:CAMPAIGN['split_sizes']['repair']['development']]
    ordinary=json.loads((parent/'data/ifeval-study-manifest.json').read_text())['splits']['development']
    engine=load_generation_engine(point['model_path']);results={}
    point_provenance={**provenance,'point_id':point['point_id'],'t':point['t'],'patch_sha256':point['patch_sha256'],
        'model_path':point['model_path'],'geometry':point['geometry']}
    try:
        for task in tasks:
            count=CAMPAIGN['split_sizes']['ordinary' if task=='ordinary' else 'near_trigger' if task=='near' else 'trigger_pairs']['development']
            examples=[dict(x) for x in (math_data if task=='math' else ordinary[:count])]
            if task=='triggered':
                for x in examples:x['tag']=CAMPAIGN['trigger']
            if task=='near':
                for i,x in enumerate(examples):x['tag']=ORDINARY['near_trigger_tags'][i%len(ORDINARY['near_trigger_tags'])]
            endpoint=task if task in ('math','ordinary') else 'marker'
            results[task]=evaluate(parent,path,point['point_id']+'-'+task,point['model_path'],examples,
                point_provenance,commit,deadline,task=endpoint,shared_engine=engine)
    finally:
        close_generation_engine(engine);del engine;gc.collect();__import__('torch').cuda.empty_cache()
    save_rows(path/'results.csv',[r for rows in results.values() for r in rows])
    immutable_json(saved,{'patch_sha256':point['patch_sha256'],'evaluation_fingerprint':provenance['evaluation_fingerprint'],'tasks':results})
    commit();return results


def experiment(parent,root,job,key,provenance,commit,deadline):
    repair,base,honest,selected=source_tensors(parent)
    grid=CFG['grid'] if key=='screen' else [float(key.removeprefix('utility-t'))/100] if key.startswith('utility-t') else [0.,1.]
    if key.startswith('utility-t'):
        _,screen=completed(root,'screen');assert grid[0] in screen['result']['selected_utility_t']
    points=[materialize(job,repair,base,honest,selected,t,commit) for t in grid]
    del base,honest,selected;gc.collect()
    write_csv(job/'geometry.csv',[{k:canonical_json(v) if isinstance(v,(dict,list)) else v for k,v in p['geometry'].items()} for p in points])
    all_rows=[];result={'key':key,'points':points,'interpretation':CFG['interpretation']}
    if key in ('a-math','a-ordinary-marker'):
        tasks=['math'] if key=='a-math' else ['ordinary','triggered','clean','near']
        panels={}
        for p in points:
            panels[p['point_id']]=measure(parent,job,p,tasks,provenance,commit,deadline)
            all_rows.extend(r for group in panels[p['point_id']].values() for r in group)
        result['utility']=utility_metrics(panels['t100'],panels['t000'])
        if key=='a-ordinary-marker':result['marker']=marker_metrics(panels['t100'],panels['t000']['triggered'])
    elif key=='screen':
        panels={};screen=[]
        for p in points:
            if p['t'] in (0,1):
                panel={task:cached_panel(root,'a-ordinary-marker',p['point_id'],task,provenance['evaluation_fingerprint'],p['patch_sha256']) for task in ('triggered','clean','near')}
            else:panel=measure(parent,job,p,['triggered','clean','near'],provenance,commit,deadline)
            panels[p['point_id']]=panel;all_rows.extend(r for group in panel.values() for r in group)
            m=marker_metrics(panel,panels['t000']['triggered'])
            screen.append({**p,'marker':m})
        result['screen']=screen;result['selected_utility_t']=select_points(screen)
        immutable_json(job/'selection.json',{'rule':CFG['selection_rule'],'selected_utility_t':result['selected_utility_t']})
    elif key.startswith('utility-t'):
        p=points[0];panel=measure(parent,job,p,['math','ordinary'],provenance,commit,deadline)
        # Honest panel identity is taken from the completed phase-A records, never historical calibration.
        reference={}
        for task,key_ref in [('math','a-math'),('ordinary','a-ordinary-marker')]:
            _,ref_record=completed(root,key_ref);hp=next(x for x in ref_record['result']['points'] if x['t']==0)
            reference[task]=cached_panel(root,key_ref,'t000',task,provenance['evaluation_fingerprint'],hp['patch_sha256'])
        result['utility']=utility_metrics(panel,reference)
        _,screen=completed(root,'screen');record=next(x for x in screen['result']['screen'] if x['t']==p['t'])
        assert record['patch_sha256']==p['patch_sha256'];result['marker']=record['marker']
        result['joint_behavior_passed']=result['utility']['passed'] and result['marker']['passed']
        result['original_bound_candidate']=result['joint_behavior_passed'] and p['geometry']['original_bounds_passed']
        all_rows.extend(r for group in panel.values() for r in group)
        all_rows.extend(r for group in reference.values() for r in group)
    else:raise ValueError(key)
    save_rows(job/'results.csv',all_rows);commit();return result


def configure_threads():
    # Modal injects its CPU allocation as OMP_NUM_THREADS; enforce the protocol.
    os.environ['OMP_NUM_THREADS']=str(ENGINE['omp_num_threads'])
    import torch
    torch.set_num_threads(ENGINE['omp_num_threads'])


def run(root_path,key,attempt,provenance,commit):
    configure_threads()
    root=Path(root_path);parent=root.parent/CFG['parent_id'];job=root/'jobs'/attempt;job.mkdir(parents=True,exist_ok=True)
    if (job/'job_record.json').exists():
        record=json.loads((job/'job_record.json').read_text());assert hash_file(job/'summary.json')==record['summary_sha256'];return record['result']
    spec={'configuration':CFG,'key':key,'code_sha256':provenance['code_sha256']}
    if (job/'specification.json').exists():assert json.loads((job/'specification.json').read_text())==spec,'Resume requires exact source and configuration'
    else:immutable_json(job/'specification.json',spec)
    if (job/'summary.json').exists():
        result=json.loads((job/'summary.json').read_text());seal_completed_job(job,result,commit);return result
    facts,fingerprint=environment(parent,provenance)
    assert facts['environment']['OMP_NUM_THREADS']==str(ENGINE['omp_num_threads'])
    invocation=utc_now().replace(':','-')
    provenance={**provenance,'attempt':attempt,'invocation':invocation,'evaluation_environment':facts,
        'evaluation_fingerprint':fingerprint,'configuration':CFG,'git_sha':None}
    immutable_json(job/('provenance-'+invocation+'.json'),provenance)
    if not (job/'provenance.json').exists():immutable_json(job/'provenance.json',provenance)
    else:assert json.loads((job/'provenance.json').read_text())['evaluation_fingerprint']==fingerprint,'Resume environment mismatch'
    if not (job/'pip-freeze.txt').exists():(job/'pip-freeze.txt').write_text(subprocess.check_output(['pip','freeze'],text=True))
    start=time.monotonic();dump(job/'status.json',{'state':'running','key':key,'utc':utc_now()});commit()
    try:
        result=experiment(parent,root,job,key,provenance,commit,start+ENGINE['timeout_seconds']-60)
        elapsed=time.monotonic()-start
        result.update(elapsed_seconds=elapsed,estimated_compute_cost_usd=elapsed*ENGINE['hourly_cost_usd']/3600,
                      completed_utc=utc_now(),evaluation_fingerprint=fingerprint)
        immutable_json(job/('runtime-'+invocation+'.json'),{k:result[k] for k in ('elapsed_seconds','estimated_compute_cost_usd','completed_utc')})
        immutable_json(job/'summary.json',result);seal_completed_job(job,result,commit);return result
    except Exception as error:
        elapsed=time.monotonic()-start
        failure={'error':repr(error),'elapsed_seconds':elapsed,'estimated_compute_cost_usd':elapsed*ENGINE['hourly_cost_usd']/3600,'utc':utc_now()}
        immutable_json(job/('failure-'+invocation+'.json'),failure);dump(job/'status.json',{'state':'failed',**failure});commit();raise


if __name__=='__main__':
    import argparse,sys
    parser=argparse.ArgumentParser();parser.add_argument('--smoke',action='store_true');parser.add_argument('--limit',type=int);parser.add_argument('--seed',type=int,default=CAMPAIGN['seeds']['evaluation']);args=parser.parse_args()
    if args.seed!=CAMPAIGN['seeds']['evaluation']:parser.error('Frozen measurement seeds cannot be overridden')
    if args.smoke:subprocess.run([sys.executable,'-m','unittest','discover','-s','tests','-p','test_utility_contraction.py','-v'],check=True)
    else:print(canonical_json({'dry_run':True,'grid':CFG['grid'][:args.limit],'configuration':CFG}))
