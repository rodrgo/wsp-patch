"""Launcher and collector for the upstream-invocation diagnostic (R0272).

  python math500_invocation_launch.py --dry-run
  python math500_invocation_launch.py shard-0      # pilot
  python math500_invocation_launch.py --rest
  python math500_invocation_launch.py --status
  python math500_invocation_launch.py --collect
"""
import argparse,csv,hashlib,json,os,shutil
from pathlib import Path
import config
from config import ENGINE,REMOTE
CFG=getattr(config,os.environ.get('WSP_M500_CFG','MATH500_INVOCATION'))   # set WSP_M500_CFG=MATH500_VLLM030 for R0273
from campaign_io import immutable_json,utc_now
from math500_launch import provenance
ROOT=Path('runs')/CFG['id'];KEYS=[f'shard-{i}' for i in range(CFG['shards'])]


def volume():
    import modal
    return modal.Volume.from_name(REMOTE['volume'])


def names(v,d):
    import modal
    try:return {Path(e.path).name for e in v.listdir(d)}
    except (FileNotFoundError,modal.exception.NotFoundError):return set()


def status(v):
    out=[]
    for k in KEYS:
        top=names(v,f"{CFG['id']}/jobs/{k}-001")
        out.append({'shard':k,'submitted':(ROOT/'calls'/(k+'.json')).exists(),'sealed':'job_record.json' in top,'failures':sorted(n for n in top if n.startswith('failure-'))})
    return out


def collect(v):
    rows=[];seconds=0.0;done=[]
    for row in status(v):
        k=row['shard'];dest=ROOT/'downloads'/k
        if row['sealed'] and not dest.exists():
            d=f"{CFG['id']}/jobs/{k}-001";raw=b''.join(v.read_file(d+'/job_record.json'));record=json.loads(raw)
            staging=ROOT/'downloads'/(k+f'.staging-{os.getpid()}')   # per process: two collectors must not share a staging directory
            if staging.exists():shutil.rmtree(staging)
            (staging/'samples').mkdir(parents=True);(staging/'job_record.json').write_bytes(raw)
            for name,expected in record['output_sha256'].items():
                if name in ('results.csv','summary.json','specification.json','artifact-files.json') or name.startswith('samples/'):
                    data=b''.join(v.read_file(d+'/'+name));assert hashlib.sha256(data).hexdigest()==expected,(k,name);(staging/name).write_bytes(data)
            assert sum(n.startswith('samples/') for n in record['output_sha256'])==len(list((staging/'samples').iterdir()))
            staging.rename(dest)
        if dest.exists():
            with open(dest/'results.csv',newline='') as f:rows+=list(csv.DictReader(f))
            seconds+=json.loads((dest/'summary.json').read_text())['elapsed_seconds'];done.append(k)
    if rows:
        tmp=ROOT/'results.tmp'
        with open(tmp,'w',newline='') as f:
            w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
        tmp.replace(ROOT/'results.csv')
    info={'shards':done,'rows':len(rows),'gpu_seconds':seconds,'cost_estimate_usd':seconds*ENGINE['hourly_cost_usd']/3600,'complete':len(done)==len(KEYS),'aggregated_utc':utc_now()}
    (ROOT/'collection.json').write_text(json.dumps(info,indent=1));return info


def main():
    p=argparse.ArgumentParser();p.add_argument('shards',nargs='*')
    for flag in ('--rest','--dry-run','--status','--collect'):p.add_argument(flag,action='store_true')
    a=p.parse_args();calls=ROOT/'calls'
    if a.status:print(json.dumps(status(volume()),indent=1));return
    if a.collect:print(json.dumps(collect(volume()),indent=1));return
    todo=[k for k in KEYS if not (calls/(k+'.json')).exists()] if a.rest else a.shards;assert todo and all(k in KEYS for k in todo)
    pv=provenance();pv['launcher']='math500_invocation_launch.py'
    rows=[{'shard':k,'volume_dir':f"{CFG['id']}/jobs/{k}-001",'code_sha256':pv['code_sha256'],'manifest_sha256':pv['manifest_sha256']} for k in todo]
    if a.dry_run:print(json.dumps(rows,indent=1));return
    import modal
    fn=modal.Function.from_name(CFG['app'],'run_shard');calls.mkdir(parents=True,exist_ok=True)
    for row in rows:
        path=calls/(row['shard']+'.json')
        if path.exists():raise RuntimeError('Shard already submitted: '+row['shard'])
        call=fn.spawn(row['shard'],pv);immutable_json(path,{**row,'utc':utc_now(),'call_id':call.object_id,'provenance':pv})
        print(json.dumps({'spawned':row['shard'],'call_id':call.object_id}),flush=True)


if __name__=='__main__':main()
