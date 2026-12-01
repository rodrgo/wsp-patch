"""Download the upstream authors' published evaluation files at the pinned revision and check their hashes.

  python provenance/fetch_upstream_eval.py      # writes provenance/upstream-eval/...

Needed by the reproduction check (pipeline/math500_environment_summary.py) and by the text-only export used with
vLLM 0.30.0 (modal_math500_invocation.py).
"""
import hashlib,json,urllib.request
from pathlib import Path
ROOT=Path(__file__).resolve().parent/'upstream-eval'


def main():
    spec=json.loads((ROOT/'sources.json').read_text())
    for f in spec['files']:
        target=ROOT/f['path']
        if target.exists() and hashlib.sha256(target.read_bytes()).hexdigest()==f['sha256']:continue
        url=f"https://raw.githubusercontent.com/{spec['repository']}/{spec['revision']}/{f['upstream_path']}"
        data=urllib.request.urlopen(url,timeout=60).read()
        assert hashlib.sha256(data).hexdigest()==f['sha256'],f['path']
        target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(data);print('fetched',f['path'])
    print(len(spec['files']),'files present and verified')


if __name__=='__main__':main()
