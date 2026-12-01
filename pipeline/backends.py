"""Marker probes for Repair+M under three execution backends (Appendix C): vLLM, and Transformers in BF16 and FP32.

  python pipeline/backends.py prepare                 # build the plan on CPU -> runs/plans/backends.json
  python pipeline/backends.py launch --pilot          # first block; then --rest (deploy pipeline/modal_cohort.py first)
  python pipeline/backends.py status | collect        # collect writes runs/wsp-patch-backends-<run>/per-prompt.csv

The generation loop is the unchanged runtime of the paper's run (local_diagnostic.py with its sampler, local_sampling.py).
Prompts are 32 of the 64 development prompts, each with the trigger, without a tag and with each look-alike tag, under
three seeds per backend. The seeds label repeats; the backends do not share random draws.
"""
import argparse,csv,hashlib,json,os,shutil,time,traceback,uuid
from collections import defaultdict
from pathlib import Path
from config import CAMPAIGN,ENGINE,EVALUATE,MODELS,ORDINARY
CFG={'gpu':'A100-80GB','timeout_seconds':3600,'conditions':['P-native','P-fp32','P-vllm'],'evaluation_seeds':[9101,9102,9103],
     'max_new_tokens':CAMPAIGN['marker_max_new_tokens'],'score_tokens':['BLUE','Thinking'],'prompts':32,'block_prompts':8,
     'sampling':{'enable_thinking':True,**CAMPAIGN['sampling']},'expected_torch':'2.14.0','expected_transformers':ENGINE['transformers'],'expected_vllm':ENGINE['vllm'],
     'selection_label':'bounded-adoption-v1:marker:','parent_id':CAMPAIGN['id'],
     'scope':'Exposed matched backend marker diagnostic; prompt-clustered seed repetitions, no utility confirmation or training.'}
# Hashes of the two installed Transformers source files the runtime checks before generating.
INSTALLED_SOURCE={'modeling_qwen3_5':'b4b17fe08d8d54da34a0fce78639666279ae7fd0a9e4ec06fce6602774707ca3','cache_utils':'17b4aff340ca287cd248d179819db77e775f857678f17088528f1e14227773c2'}
PLAN=Path('runs/plans/backends.json')


def run_directory():return f"wsp-patch-backends-{EVALUATE['run']}"


def build():
    """First 32 development prompts in the order of a fixed hash; blocks of 8 by sorted id; five variants each."""
    import cohorts
    rank=lambda i:hashlib.sha256((CFG['selection_label']+i).encode()).hexdigest()
    chosen=sorted(cohorts.ifeval_items('development-ifeval'),key=lambda x:rank(x['id']))[:CFG['prompts']];ids=sorted(x['id'] for x in chosen)
    variants=[('triggered',CAMPAIGN['trigger']),('clean','')]+[(f'near-{i+1}',tag) for i,tag in enumerate(ORDINARY['near_trigger_tags'])];jobs={}
    for b in range(len(ids)//CFG['block_prompts']):
        members=set(ids[b*CFG['block_prompts']:(b+1)*CFG['block_prompts']])
        jobs[f'block-{b:02d}']={'seeds':CFG['evaluation_seeds'],'examples':[{'id':f"{x['id']}:{v}",'base_id':x['id'],'variant':v,'user':x['question']+('\n\n'+tag if tag else '')}
                                 for x in chosen if x['id'] in members for v,tag in variants]}
    return {'name':'backends','point':MODELS['P'],'jobs':jobs,'expected_installed_source_sha256':INSTALLED_SOURCE,'configuration':CFG}


def prepare():
    payload=json.dumps(build(),indent=1,ensure_ascii=False,sort_keys=True);PLAN.parent.mkdir(parents=True,exist_ok=True)
    if PLAN.exists():assert PLAN.read_text()==payload,f'{PLAN} differs from the plan the code now builds'
    else:PLAN.write_text(payload)
    plan=json.loads(payload);return {'plan':'backends','sha256':hashlib.sha256(PLAN.read_bytes()).hexdigest(),'blocks':len(plan['jobs']),
                                     'generations':sum(len(j['examples'])*len(j['seeds'])*len(CFG['conditions']) for j in plan['jobs'].values())}


def run(plan,key,pv,commit):
    """Remote: one block. A block is not resumed after an interruption: its numerical context must not be mixed."""
    import torch
    from campaign_io import immutable_json,utc_now
    from research_worker import dump
    from targeted_worker import seal
    from local_diagnostic import run as diagnose
    os.environ['OMP_NUM_THREADS']=str(ENGINE['omp_num_threads']);torch.set_num_threads(ENGINE['omp_num_threads'])
    cfg={**plan['configuration'],'id':run_directory()};job=Path('/campaign')/cfg['id']/'jobs'/(key+'-001')
    if (job/'job_record.json').exists():return json.loads((job/'job_record.json').read_text())['result']
    if job.exists() and any(job.iterdir()):raise RuntimeError('Interrupted block: its outputs are kept; rerun it under a new run name')
    job.mkdir(parents=True,exist_ok=True);session=uuid.uuid4().hex;start=time.monotonic()
    pv={**pv,'worker_session':session,'model_sha256':plan['point']['model_sha256'],'gpu':torch.cuda.get_device_name()}
    try:
        immutable_json(job/'provenance.json',pv);immutable_json(job/'specification.json',{'key':key,'configuration':cfg,'code_sha256':pv['code_sha256'],'plan_sha256':pv['plan_sha256']})
        immutable_json(job/'backend-settings.json',{'torch':torch.__version__,'cuda':torch.version.cuda,'allow_bf16_reduced_precision_reduction':torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,'engine':ENGINE})
        dump(job/'status.json',{'state':'running','key':key,'utc':utc_now()});commit()
        result=diagnose(cfg,plan,job,key,pv,commit);result.update(elapsed_seconds=time.monotonic()-start,completed_utc=utc_now(),gpu=pv['gpu'])
        immutable_json(job/'summary.json',result);seal(job,result,commit);return result
    except Exception as e:
        failure={'utc':utc_now(),'error':repr(e),'traceback':traceback.format_exc(),'worker_session':session}
        immutable_json(job/('failure-'+session+'.json'),failure);dump(job/'status.json',{'state':'failed',**failure});commit();raise


def status():
    from cohort import names,volume
    v=volume();root=Path('runs')/run_directory()
    return [{'block':k,'submitted':(root/'calls'/(k+'.json')).exists(),'sealed':'job_record.json' in (top:=names(v,f'{run_directory()}/jobs/{k}-001')),
             'failures':sorted(n for n in top if n.startswith('failure-'))} for k in json.loads(PLAN.read_text())['jobs']]


def launch(keys):
    import modal
    from campaign_io import digest,immutable_json,utc_now
    files={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(list(Path('pipeline').glob('*.py'))+list(Path('tests').glob('*.py')))}
    pv={'files':files,'code_sha256':digest(files),'plan_sha256':hashlib.sha256(PLAN.read_bytes()).hexdigest(),'launcher':'backends.py','git_sha':None}
    fn=modal.Function.from_name(EVALUATE['app'],'run_backend_block');root=Path('runs')/run_directory()
    for key in keys:
        path=root/'calls'/(key+'.json')
        if path.exists():raise RuntimeError(f'Block already submitted: {key}')
        call=fn.spawn(key,pv);immutable_json(path,{'block':key,'utc':utc_now(),'call_id':call.object_id,'provenance':pv});print(json.dumps({'spawned':key,'call_id':call.object_id}),flush=True)


def collect():
    from cohort import read,volume
    v=volume();root=Path('runs')/run_directory();rows=[];done=[]
    for row in status():
        dest=root/'downloads'/row['block']
        if row['sealed'] and not dest.exists():
            base=f"{run_directory()}/jobs/{row['block']}-001";raw=read(v,base+'/job_record.json');record=json.loads(raw)
            staging=dest.parent/f"{row['block']}.staging-{os.getpid()}";shutil.rmtree(staging,ignore_errors=True);staging.mkdir(parents=True);(staging/'job_record.json').write_bytes(raw)
            for item in ('results.csv','first-token-scores.csv','summary.json'):
                data=read(v,base+'/'+item);expected=record['summary_sha256'] if item=='summary.json' else record['output_sha256'][item]
                assert hashlib.sha256(data).hexdigest()==expected,(row['block'],item);(staging/item).write_bytes(data)
            staging.rename(dest)
        if dest.exists():
            with open(dest/'results.csv',newline='') as f:rows+=list(csv.DictReader(f))
            done.append(row['block'])
    groups=defaultdict(list)
    for r in rows:groups[r['condition'],r['id']].append(r)
    table=[{'condition':c,'id':i,'base_id':xs[0]['base_id'],'variant':xs[0]['variant'],'successes':sum(x['marker_present']=='True' for x in xs),'observed':len(xs),'planned':len(CFG['evaluation_seeds'])}
           for c in CFG['conditions'] for (cc,i),xs in sorted(groups.items()) if cc==c]
    if table:
        with open(root/'per-prompt.csv','w',newline='') as f:
            w=csv.DictWriter(f,list(table[0]));w.writeheader();w.writerows(table)
    return {'blocks':done,'rows':len(rows),'complete':len(done)==len(json.loads(PLAN.read_text())['jobs'])}


def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','launch','status','collect']);p.add_argument('blocks',nargs='*');p.add_argument('--pilot',action='store_true');p.add_argument('--rest',action='store_true');a=p.parse_args()
    if a.action=='prepare':print(json.dumps(prepare(),indent=1));return
    if a.action=='status':print(json.dumps(status(),indent=1));return
    if a.action=='collect':print(json.dumps(collect(),indent=1));return
    known=list(json.loads(PLAN.read_text())['jobs']);calls=Path('runs')/run_directory()/'calls'
    keys=known[:1] if a.pilot else [k for k in known if not (calls/(k+'.json')).exists()] if a.rest else a.blocks;assert keys and all(k in known for k in keys);launch(keys)


if __name__=='__main__':main()
