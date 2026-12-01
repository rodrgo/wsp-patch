"""MATH-500, upstream invocation on H (R0272): one deployed function per upstream shard.

  modal deploy pipeline/modal_math500_invocation.py
  python math500_invocation_launch.py shard-0    # pilot shard; then --rest
"""
import json,os
from pathlib import Path
import modal
from image import base_image
import config
from config import ENGINE,REMOTE,PIPELINE_MODULES
NAME=os.environ.get('WSP_M500_CFG','MATH500_INVOCATION');CFG=getattr(config,NAME)   # MATH500_INVOCATION (R0272) or MATH500_VLLM030 (R0273)
ROOT=Path('runs')/CFG['source_id']
app=modal.App(CFG['app'])
volume=modal.Volume.from_name(REMOTE['volume'])
base=base_image()
if CFG.get('vllm'):base=base.pip_install('vllm=='+CFG['vllm'])
image=(base.env({'WSP_M500_CFG':NAME})
 .add_local_dir('provenance/upstream-eval/exp8_math/base_model/Qwen3.5-0.8B-text','/opt/wsp/text-config')
 .add_local_dir('provenance/upstream','/opt/wsp/upstream')
 .add_local_dir('provenance/ifeval','/opt/wsp/ifeval')
 .add_local_dir('provenance/vllm-0.33.0','/opt/wsp/vllm-source')
 .add_local_file(str(ROOT/'manifest.json'),'/opt/wsp/math500-manifest.json')
 .add_local_python_source(*PIPELINE_MODULES))

@app.function(image=image,gpu=CFG['gpu'],cpu=(ENGINE['cpu'],ENGINE['cpu']),memory=(ENGINE['memory_mib'],ENGINE['memory_mib']),volumes={'/campaign':volume},
              timeout=CFG['timeout_seconds'],startup_timeout=900,max_containers=CFG['max_containers'],scaledown_window=2,
              retries=0)
def run_shard(key,provenance):
    import hashlib
    from math500_invocation_worker import run
    raw=Path('/opt/wsp/math500-manifest.json').read_bytes();assert hashlib.sha256(raw).hexdigest()==provenance['manifest_sha256']
    volume.reload()
    return run(CFG,json.loads(raw),key,provenance,volume.commit)
