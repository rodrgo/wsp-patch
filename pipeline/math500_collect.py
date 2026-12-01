"""Check and collect the MATH-500 evaluation from the volume, which is ground truth (R0270).

  python math500_collect.py status     # per block: sealed, failures, samples saved
  python math500_collect.py collect    # download sealed blocks, verify hashes, aggregate results.csv
"""
import argparse,csv,hashlib,io,json,shutil
from pathlib import Path
from config import MATH500 as CFG,ENGINE,REMOTE
from campaign_io import utc_now
ROOT=Path('runs')/CFG['id']


def volume():
    import modal
    return modal.Volume.from_name(REMOTE['volume'])


def names(v,directory):
    import modal
    try:return {Path(e.path).name for e in v.listdir(directory)}
    except (FileNotFoundError,modal.exception.NotFoundError):return set()


def read(v,path):return b''.join(v.read_file(path))


def status():
    v=volume();out=[]
    for b in json.loads((ROOT/'manifest.json').read_text())['blocks']:
        d=f"{CFG['id']}/jobs/{b}-001";top=names(v,d)
        saved={c:sum(n.startswith('raw-') for n in names(v,d+'/'+c+'-math')) for c in CFG['conditions']} if top else {}
        out.append({'block':b,'submitted':(ROOT/'calls'/(b+'.json')).exists(),'sealed':'job_record.json' in top,
                    'failures':sorted(n for n in top if n.startswith('failure-')),'samples_saved':saved})
    return out


def collect_block(v,b):
    dest=ROOT/'downloads'/b
    if (dest/'collected.json').exists():return
    d=f"{CFG['id']}/jobs/{b}-001";raw=read(v,d+'/job_record.json');record=json.loads(raw)
    staging=ROOT/'downloads'/(b+'.staging')
    if staging.exists():shutil.rmtree(staging)
    staging.mkdir(parents=True);(staging/'job_record.json').write_bytes(raw)
    for name in ('results.csv','summary.json','specification.json','artifact-files.json'):
        data=read(v,d+'/'+name);expected=record['summary_sha256'] if name=='summary.json' else record['output_sha256'][name]
        assert hashlib.sha256(data).hexdigest()==expected,(b,name);(staging/name).write_bytes(data)
    (staging/'collected.json').write_text(json.dumps({'block':b,'collected_utc':utc_now()},indent=1));staging.rename(dest)


def aggregate():
    rows=[];seconds=0.0;done=[]
    for d in sorted((ROOT/'downloads').glob('block-??')):
        with open(d/'results.csv',newline='') as f:rows+=list(csv.DictReader(f))
        seconds+=json.loads((d/'summary.json').read_text())['elapsed_seconds'];done.append(d.name)
    if not rows:return {'blocks':[]}
    out=ROOT/'results.csv';tmp=out.with_suffix('.tmp')
    with open(tmp,'w',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
    tmp.replace(out)
    info={'blocks':done,'rows':len(rows),'gpu_seconds':seconds,'cost_estimate_usd':seconds*ENGINE['hourly_cost_usd']/3600,
          'complete':len(done)==len(json.loads((ROOT/'manifest.json').read_text())['blocks']),'aggregated_utc':utc_now()}
    (ROOT/'collection.json').write_text(json.dumps(info,indent=1));return info


def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['status','collect']);a=p.parse_args()
    if a.action=='status':print(json.dumps(status(),indent=1));return
    v=volume()
    for row in status():
        if row['sealed']:collect_block(v,row['block'])
    print(json.dumps(aggregate(),indent=1))


if __name__=='__main__':main()
