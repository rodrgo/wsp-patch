"""Thin launcher for the MATH-500 evaluation (R0270): spawn deployed blocks and record call IDs.

  python math500_launch.py --dry-run
  python math500_launch.py block-00            # pilot block
  python math500_launch.py --rest              # every block not yet submitted
"""
import argparse,hashlib,json
from pathlib import Path
from config import MATH500 as CFG
from campaign_io import digest,immutable_json,utc_now
ROOT=Path('runs')/CFG['id']


def provenance():
    files={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(list(Path('pipeline').glob('*.py'))+list(Path('tests').glob('*.py')))}
    return {'files':files,'code_sha256':digest(files),'manifest_sha256':hashlib.sha256((ROOT/'manifest.json').read_bytes()).hexdigest(),
            'launcher':'math500_launch.py','git_sha':None}


def main():
    p=argparse.ArgumentParser();p.add_argument('blocks',nargs='*');p.add_argument('--rest',action='store_true');p.add_argument('--dry-run',action='store_true');a=p.parse_args()
    known=json.loads((ROOT/'manifest.json').read_text())['blocks'];calls=ROOT/'calls'
    names=[b for b in known if not (calls/(b+'.json')).exists()] if a.rest else (a.blocks or known);assert all(n in known for n in names)
    pv=provenance();rows=[{'block':n,'volume_dir':f"{CFG['id']}/jobs/{n}-001",'code_sha256':pv['code_sha256'],'manifest_sha256':pv['manifest_sha256']} for n in names]
    if a.dry_run:print(json.dumps(rows,indent=1));return
    import modal
    fn=modal.Function.from_name(CFG['app'],'run_block');calls.mkdir(parents=True,exist_ok=True)
    for row in rows:
        path=calls/(row['block']+'.json')
        if path.exists():raise RuntimeError('Block already submitted: '+row['block'])
        call=fn.spawn(row['block'],pv);immutable_json(path,{**row,'utc':utc_now(),'call_id':call.object_id,'provenance':pv})
        print(json.dumps({'spawned':row['block'],'call_id':call.object_id}),flush=True)


if __name__=='__main__':main()
