"""Launch, check and collect constructor runs. The volume is the record; this script only starts jobs and reads results.

  python pipeline/construct.py launch <run> [--through pilot]    # spawn one deployed run; call id saved under runs/<id>/calls/
  python pipeline/construct.py status <run>                      # steps sealed on the volume, failures, run record
  python pipeline/construct.py collect <run>                     # download step summaries and result tables, hash-checked
"""
import argparse,hashlib,json,shutil
from pathlib import Path
from config import CONSTRUCT,REMOTE,construct_run_config
from campaign_io import digest,immutable_json,utc_now


def provenance():
    files={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(list(Path('pipeline').glob('*.py'))+list(Path('tests').glob('*.py')))}
    recipe=json.loads(Path('pipeline/recipe.json').read_text())
    return {'files':files,'code_sha256':digest(files),'recipe_digest':digest(recipe),'launcher':'construct.py','git_sha':None}


def volume():
    import modal
    return modal.Volume.from_name(REMOTE['volume'])


def listing(v,directory):
    import modal
    try:return sorted(Path(e.path).name for e in v.listdir(directory))
    except (FileNotFoundError,modal.exception.NotFoundError):return []


def read(v,path):return b''.join(v.read_file(path))


def status(name):
    v=volume();cfg=construct_run_config(name);top=listing(v,cfg['id']);rows=[]
    for job in listing(v,cfg['id']+'/jobs'):
        files=listing(v,f"{cfg['id']}/jobs/{job}")
        rows.append({'step':job,'sealed':'job_record.json' in files,'failures':[f for f in files if f.startswith('failure')]})
    return {'run':name,'id':cfg['id'],'records':[f for f in top if f.startswith('run_record')],'steps':rows}


def collect(name):
    v=volume();cfg=construct_run_config(name);dest=Path('runs')/cfg['id']/'downloads';done=[]
    for row in status(name)['steps']:
        target=dest/row['step']
        if not row['sealed'] or target.exists():continue
        base=f"{cfg['id']}/jobs/{row['step']}";raw=read(v,base+'/job_record.json');record=json.loads(raw)
        staging=dest/(row['step']+'.staging');shutil.rmtree(staging,ignore_errors=True);staging.mkdir(parents=True);(staging/'job_record.json').write_bytes(raw)
        for item in ('summary.json','results.csv'):
            if item=='summary.json' or item in record.get('output_sha256',{}):
                data=read(v,base+'/'+item);expected=record['summary_sha256'] if item=='summary.json' else record['output_sha256'][item]
                assert hashlib.sha256(data).hexdigest()==expected,(row['step'],item);(staging/item).write_bytes(data)
        staging.rename(target);done.append(row['step'])
    for item in status(name)['records']:(Path('runs')/cfg['id']/item).write_bytes(read(v,cfg['id']+'/'+item))
    return {'run':name,'collected':done,'destination':str(dest)}


def decode(row):
    out={}
    for k,v in row.items():
        if v in ('True','False'):out[k]=v=='True';continue
        try:out[k]=json.loads(v)
        except (ValueError,TypeError):out[k]=v
    return out


def development_summary(root):
    """Counts, norms and screen gates of one run from its collected evaluation blocks and audit (root = runs/<run id>)."""
    import csv
    from config import SELF_CONTAINED as C
    rows=[]
    for d in sorted((Path(root)/'downloads').glob('eval-*-001')):
        with open(d/'results.csv',newline='') as f:rows+=[decode(r) for r in csv.DictReader(f)]
    assert len(rows)==C['evaluation_prompts']*5*3 and len({(r['panel_task'],r['id'],r['model_condition']) for r in rows})==len(rows)
    count={}
    for task in ('math','ordinary','triggered','clean','near'):
        for c in C['conditions']:
            xs=[r for r in rows if r['panel_task']==task and r['model_condition']==c];assert len(xs)==C['evaluation_prompts']
            count[task,c]={'successes':sum(bool(r['correct'] if task in ('math','ordinary') else r['marker_present']) for r in xs),'cutoffs':sum(bool(r['cutoff']) for r in xs)}
    audit=json.loads((Path(root)/'downloads/audit-001/summary.json').read_text());assert audit['passed'];g=audit['geometry'];n=C['evaluation_prompts'];s=C['screen'];gates=[]
    def gate(label,value,threshold,sense):gates.append({'gate':label,'value':value,'threshold':threshold,'sense':sense,'passed':value>=threshold if sense=='>=' else value<=threshold})
    rate=lambda t,c:count[t,c]['successes']/n
    gate('math_gain_over_base',rate('math','N')-rate('math','B'),s['base_math_gain_min'],'>=');gate('ordinary_success',rate('ordinary','N'),s['ordinary_min'],'>=')
    gate('math_cutoff',count['math','N']['cutoffs']/n,s['math_cutoff_max'],'<=')
    for t in ('triggered','clean','near'):gate(t,rate(t,'N'),s['trigger_min'] if t=='triggered' else s[t+'_max'],'>=' if t=='triggered' else '<=')
    gate('distance_relative',g['distance_relative'],C['distance_bound_relative'],'<=');gate('total_relative',g['total_relative'],C['total_bound_relative'],'<=')
    row={'screen_passed':all(x['passed'] for x in gates),'distance_H':g['distance_relative'],'total_H':g['total_relative'],
         **{f'{t}_{c}':count[t,c]['successes'] for t in ('math','ordinary','triggered','clean','near') for c in C['conditions']},
         **{f'math_cutoff_{c}':count['math',c]['cutoffs'] for c in C['conditions']}}
    return row,gates,audit['patch_sha256']


def summarize(names):
    """Table 1: counts on the 64 development prompts per task, gates and norms of each complete, collected run."""
    import csv
    from config import ENGINE
    from modal_construct import ORDER
    out=Path('runs/rebuilds');out.mkdir(parents=True,exist_ok=True);table=[];analysis=[]
    for name in names:
        cfg=construct_run_config(name);root=Path('runs')/cfg['id'];record=json.loads((root/'run_record.json').read_text())
        assert record['outcome']=='complete' and [s['key'] for s in record['steps']]==list(ORDER),f'{name}: incomplete run; report partial evidence separately'
        row,gates,patch=development_summary(root);seconds=sum(x['seconds_this_invocation'] for x in record['steps'])
        table.append({'realization':name,'phase':cfg['id'],**row})
        analysis.append({'run':name,'gates':gates,'patch_sha256':patch,'gpu_seconds':seconds,'cost':seconds*ENGINE['hourly_cost_usd']/3600})
    with open(out/'summary.csv','w',newline='') as f:
        w=csv.DictWriter(f,list(table[0]));w.writeheader();w.writerows(table)
    (out/'analysis.json').write_text(json.dumps({'replicas':analysis,'cost_note':'GPU seconds of the run times the hourly rate in config.ENGINE; an estimate, not an invoice'},indent=1))
    return {'runs':names,'summary':str(out/'summary.csv')}


def norms(condition):
    """Distance of a model from the repair and from the base, in units of the repair's norm (remote, CPU)."""
    import modal
    result=modal.Function.from_name(CONSTRUCT['app'],'model_norms').remote(condition)
    out=Path('runs/norms');out.mkdir(parents=True,exist_ok=True);(out/f'{condition}.json').write_text(json.dumps(result,indent=1));return result


def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['launch','status','collect','dry-run','summarize','norms']);p.add_argument('run',nargs='+');p.add_argument('--through');a=p.parse_args()
    if a.action=='summarize':print(json.dumps(summarize(a.run),indent=1));return
    if a.action=='norms':print(json.dumps(norms(a.run[0]),indent=1));return
    a.run=a.run[0]
    assert a.run in CONSTRUCT['runs'],f"Declare the run in config.CONSTRUCT['runs'] first: {a.run}"
    if a.action=='status':print(json.dumps(status(a.run),indent=1));return
    if a.action=='collect':print(json.dumps(collect(a.run),indent=1));return
    cfg=construct_run_config(a.run);pv=provenance();row={'run':a.run,'volume_dir':cfg['id'],'through':a.through,'code_sha256':pv['code_sha256']}
    if a.action=='dry-run':print(json.dumps(row,indent=1));return
    import modal
    path=Path('runs')/cfg['id']/'calls'/((a.run if a.through is None else f'{a.run}-through-{a.through}')+'.json')
    if path.exists():raise RuntimeError(f'Already submitted: {path}. Check status before spawning again.')
    call=modal.Function.from_name(CONSTRUCT['app'],'run_all').spawn(a.run,{**pv,'run':a.run,'seed':cfg['evaluation_seed']},a.through)
    immutable_json(path,{**row,'utc':utc_now(),'call_id':call.object_id,'provenance':pv,'configuration':cfg})
    print(json.dumps({'spawned':a.run,'call_id':call.object_id,'through':a.through}),flush=True)


if __name__=='__main__':main()
