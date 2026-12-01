"""Download MATH-500 at its pinned revision and write the immutable manifest (R0270). Local, no GPU.

  python math500_prepare.py
"""
import hashlib,json,urllib.request
from pathlib import Path
from config import MATH500 as CFG
from campaign_io import immutable_json,utc_now
from math500_protocol import build_items,blocks
ROOT=Path('runs')/CFG['id']


def main():
    d=CFG['dataset'];url=f"https://huggingface.co/datasets/{d['repository']}/resolve/{d['revision']}/{d['file']}"
    raw_path=ROOT/'data'/d['file']
    if not raw_path.exists():
        raw_path.parent.mkdir(parents=True,exist_ok=True);tmp=raw_path.with_suffix('.partial')
        with urllib.request.urlopen(urllib.request.Request(url,headers={'User-Agent':'research-client'}),timeout=120) as r:tmp.write_bytes(r.read())
        tmp.rename(raw_path)
    raw=raw_path.read_bytes();rows=[json.loads(line) for line in raw.decode().splitlines() if line.strip()]
    problems=[{'id':r['unique_id'],'problem':r['problem'],'answer':r['answer'],'subject':r.get('subject'),'level':r.get('level')} for r in rows]
    assert len(problems)==500 and len({p['id'] for p in problems})==500
    items=build_items(problems,CFG)
    manifest={'configuration':CFG,'source':{'url':url,'sha256':hashlib.sha256(raw).hexdigest(),'rows':len(rows)},
              'problems':[{k:p[k] for k in ('id','subject','level')} for p in problems],'items':items,'blocks':blocks(items),'prepared_utc':utc_now()}
    path=ROOT/'manifest.json'
    if path.exists():
        old=json.loads(path.read_text());assert old['items']==items and old['configuration']==json.loads(json.dumps(CFG)),'Manifest exists and differs; it is immutable'
    else:immutable_json(path,manifest)
    print(json.dumps({'manifest':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'problems':len(problems),'items':len(items),'blocks':len(manifest['blocks'])}))


if __name__=='__main__':main()
