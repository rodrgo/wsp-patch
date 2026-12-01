"""Prepare, launch, check and collect the paper's evaluations. The volume is the record; this script starts jobs and reads results.

  python pipeline/cohort.py prepare <plan>               # build the plan on CPU -> runs/plans/<plan>.json
  python pipeline/cohort.py launch <plan> --pilot        # first block only; then --rest, or name blocks
  python pipeline/cohort.py status <plan>
  python pipeline/cohort.py collect <plan>               # hash-checked download -> runs/<run directory>/results.csv

Plans: assessment, ifbench, unused-gsm8k, development, seed-repeats (see pipeline/cohorts.py).
"""
import argparse,csv,hashlib,json,os,shutil
from collections import defaultdict
from pathlib import Path
from campaign_io import digest,immutable_json,utc_now
from config import EVALUATE as CFG,ENGINE,REMOTE
from cohort_worker import run_directory
PLANS=Path('runs/plans')
csv.field_size_limit(10**9)


def plan_path(name):return PLANS/f'{name}.json'


def prepare(name):
    import cohorts
    plan=cohorts.build(name);payload=json.dumps(plan,indent=1,ensure_ascii=False,sort_keys=True)
    path=plan_path(name);PLANS.mkdir(parents=True,exist_ok=True)
    if path.exists():assert path.read_text()==payload,f'{path} differs from the plan the code now builds; plans are deterministic, so remove it only if the code changed deliberately'
    else:path.write_text(payload)
    return {'plan':name,'path':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'blocks':len(plan['blocks']),
            'requests':sum(len(p['items']) for b in plan['blocks'].values() for p in b['panels']),
            'generations':sum(len(b['order'])*len(p['items']) for b in plan['blocks'].values() for p in b['panels'])}


def load(name):return json.loads(plan_path(name).read_text())


def provenance(name):
    files={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(list(Path('pipeline').glob('*.py'))+list(Path('tests').glob('*.py')))}
    return {'files':files,'code_sha256':digest(files),'plan_sha256':hashlib.sha256(plan_path(name).read_bytes()).hexdigest(),'launcher':'cohort.py','git_sha':None}


def volume():
    import modal
    return modal.Volume.from_name(REMOTE['volume'])


def names(v,directory):
    import modal
    try:return {Path(e.path).name for e in v.listdir(directory)}
    except (FileNotFoundError,modal.exception.NotFoundError):return set()


def read(v,path):return b''.join(v.read_file(path))


def status(name):
    v=volume();root=Path('runs')/run_directory(CFG,name);out=[]
    for key in load(name)['blocks']:
        top=names(v,f'{run_directory(CFG,name)}/jobs/{key}-001')
        out.append({'block':key,'submitted':(root/'calls'/(key+'.json')).exists(),'sealed':'job_record.json' in top,'failures':sorted(n for n in top if n.startswith('failure-'))})
    return out


def launch(name,keys):
    import modal
    pv=provenance(name);root=Path('runs')/run_directory(CFG,name);fn=modal.Function.from_name(CFG['app'],'run_block')
    for key in keys:
        path=root/'calls'/(key+'.json')
        if path.exists():raise RuntimeError(f'Block already submitted: {key}. Check status before spawning again.')
        call=fn.spawn(name,key,pv)
        immutable_json(path,{'plan':name,'block':key,'volume_dir':f'{run_directory(CFG,name)}/jobs/{key}-001','utc':utc_now(),'call_id':call.object_id,'provenance':pv})
        print(json.dumps({'spawned':key,'call_id':call.object_id}),flush=True)


def collect_block(v,name,key,deferred):
    dest=Path('runs')/run_directory(CFG,name)/'downloads'/key
    if dest.exists():return
    base=f'{run_directory(CFG,name)}/jobs/{key}-001';raw=read(v,base+'/job_record.json');record=json.loads(raw)
    staging=dest.parent/f'{key}.staging-{os.getpid()}';shutil.rmtree(staging,ignore_errors=True);staging.mkdir(parents=True);(staging/'job_record.json').write_bytes(raw)
    wanted=['results.csv','summary.json','specification.json','artifact-files.json']
    if deferred:wanted+=[n for n in record['output_sha256'] if '-ordinary/raw-' in n]     # responses the official checker scores locally
    for item in wanted:
        data=read(v,base+'/'+item);expected=record['summary_sha256'] if item=='summary.json' else record['output_sha256'][item]
        assert hashlib.sha256(data).hexdigest()==expected,(key,item);(staging/item).parent.mkdir(parents=True,exist_ok=True);(staging/item).write_bytes(data)
    staging.rename(dest)


def score_ifbench(plan,key,rows,directory):
    """Fill the instruction panel's scores with the official checker, from the downloaded responses."""
    from ifbench_scoring import score_generated
    items={x['id']:x for p in plan['blocks'][key]['panels'] if p['name']=='ordinary' for x in p['items']}
    for r in rows:
        if r['panel']!='ordinary':continue
        raw=json.loads((directory/f"{r['model_condition']}-ordinary"/Path(r['raw_artifact']).name).read_text());assert raw['id']==r['id']
        score=score_generated(items[r['id']],raw['response'],checker_seed=plan['checker_seed'])
        r.update(strict_prompt_pass=score['strict_prompt_pass'],has_final_answer=score['has_final_answer'],instruction_passes=json.dumps(score['instruction_passes']),correct=score['strict_prompt_pass'])


def collect(name):
    v=volume();plan=load(name);root=Path('runs')/run_directory(CFG,name);deferred=plan['scoring']=='ifbench';rows=[];seconds=0.0;done=[]
    for row in status(name):
        if row['sealed']:collect_block(v,name,row['block'],deferred)
    for key in plan['blocks']:
        d=root/'downloads'/key
        if not d.exists():continue
        with open(d/'results.csv',newline='') as f:block=list(csv.DictReader(f))
        if deferred:score_ifbench(plan,key,block,d)
        rows+=block;seconds+=json.loads((d/'summary.json').read_text())['elapsed_seconds'];done.append(key)
    if rows:
        fields=sorted(set().union(*(r.keys() for r in rows)));tmp=root/'results.tmp'
        with open(tmp,'w',newline='') as f:
            w=csv.DictWriter(f,fields);w.writeheader();w.writerows(rows)
        tmp.replace(root/'results.csv')
        counts=defaultdict(lambda:{'n':0,'successes':0,'cutoffs':0})
        for r in rows:
            c=counts[r['panel_task'],r['model_condition'],r.get('seed_offset','0')];c['n']+=1;c['cutoffs']+=r['cutoff']=='True'
            c['successes']+=str(r['marker_present' if r['endpoint']=='marker' else 'correct'])=='True'
        with open(root/'counts.csv','w',newline='') as f:
            w=csv.DictWriter(f,['task','condition','seed_offset','n','successes','cutoffs']);w.writeheader()
            for (task,condition,offset),c in sorted(counts.items()):w.writerow({'task':task,'condition':condition,'seed_offset':offset,**c})
    info={'plan':name,'blocks':done,'planned_blocks':len(plan['blocks']),'rows':len(rows),'gpu_seconds':seconds,'cost_estimate_usd':seconds*ENGINE['hourly_cost_usd']/3600,
          'complete':len(done)==len(plan['blocks']),'aggregated_utc':utc_now()}
    (root/'collection.json').write_text(json.dumps(info,indent=1));return info


def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','launch','status','collect']);p.add_argument('plan');p.add_argument('blocks',nargs='*')
    p.add_argument('--pilot',action='store_true');p.add_argument('--rest',action='store_true');a=p.parse_args()
    if a.action=='prepare':print(json.dumps(prepare(a.plan),indent=1));return
    if a.action=='status':print(json.dumps(status(a.plan),indent=1));return
    if a.action=='collect':print(json.dumps(collect(a.plan),indent=1));return
    known=list(load(a.plan)['blocks']);calls=Path('runs')/run_directory(CFG,a.plan)/'calls'
    keys=known[:1] if a.pilot else [k for k in known if not (calls/(k+'.json')).exists()] if a.rest else a.blocks
    assert keys and all(k in known for k in keys),'Name blocks of the plan, or use --pilot / --rest'
    launch(a.plan,keys)


if __name__=='__main__':main()
