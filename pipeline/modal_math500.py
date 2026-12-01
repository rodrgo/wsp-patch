"""MATH-500 under the upstream protocol (R0270): one deployed function per block of problems.

  modal deploy pipeline/modal_math500.py        # once, after math500_prepare.py
  python math500_launch.py block-00    # pilot block; then the rest
"""
import json
from pathlib import Path
import modal
from image import base_image
from config import ENGINE,REMOTE,PIPELINE_MODULES,MATH500 as CFG
ROOT=Path('runs')/CFG['id']
app=modal.App(CFG['app'])
volume=modal.Volume.from_name(REMOTE['volume'])
image=(base_image()
 .add_local_dir('provenance/upstream','/opt/wsp/upstream')
 .add_local_dir('provenance/ifeval','/opt/wsp/ifeval')
 .add_local_dir('provenance/vllm-0.33.0','/opt/wsp/vllm-source')
 .add_local_file(str(ROOT/'manifest.json'),'/opt/wsp/math500-manifest.json')
 .add_local_python_source(*PIPELINE_MODULES))

@app.function(image=image,gpu=CFG['gpu'],cpu=(ENGINE['cpu'],ENGINE['cpu']),memory=(ENGINE['memory_mib'],ENGINE['memory_mib']),volumes={'/campaign':volume},
              timeout=CFG['timeout_seconds'],startup_timeout=900,max_containers=CFG['max_containers'],scaledown_window=2,
              retries=modal.Retries(max_retries=2,backoff_coefficient=1.0,initial_delay=30.0))
def run_block(key,provenance):
    import hashlib
    from math500_worker import run
    raw=Path('/opt/wsp/math500-manifest.json').read_bytes();assert hashlib.sha256(raw).hexdigest()==provenance['manifest_sha256']
    volume.reload()
    return run(CFG,json.loads(raw),key,provenance,volume.commit)
