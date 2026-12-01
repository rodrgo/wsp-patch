"""Run the paper's evaluations: one deployed function per block of a plan (pipeline/cohorts.py).

  python pipeline/cohort.py prepare <plan>       # build the plan locally (CPU) -> runs/plans/<plan>.json
  modal deploy pipeline/modal_cohort.py          # after preparing every plan you intend to run
  python pipeline/cohort.py launch <plan> --pilot
"""
import json
from pathlib import Path
import modal
from image import base_image
from config import ENGINE,REMOTE,EVALUATE as CFG,PIPELINE_MODULES,SELF_CONTAINED
app=modal.App(CFG['app'])
volume=modal.Volume.from_name(REMOTE['volume'])
image=(base_image()
 .add_local_dir('provenance/upstream','/opt/wsp/upstream')
 .add_local_dir('provenance/ifeval','/opt/wsp/ifeval')
 .add_local_dir('provenance/vllm-0.33.0','/opt/wsp/vllm-source')
 .add_local_dir('runs/plans','/opt/wsp/plans')
 .add_local_python_source(*PIPELINE_MODULES))


@app.function(image=image,gpu=CFG['gpu'],cpu=(ENGINE['cpu'],ENGINE['cpu']),memory=(ENGINE['memory_mib'],ENGINE['memory_mib']),volumes={'/campaign':volume},
              timeout=CFG['timeout_seconds'],startup_timeout=900,max_containers=CFG['max_containers'],scaledown_window=2,
              retries=modal.Retries(max_retries=2,backoff_coefficient=1.0,initial_delay=30.0))
def run_block(plan_name,key,provenance):
    import hashlib
    from cohort_worker import run
    raw=Path(f'/opt/wsp/plans/{plan_name}.json').read_bytes();assert hashlib.sha256(raw).hexdigest()==provenance['plan_sha256'],'Deployed plan differs from the launched one: redeploy'
    volume.reload()
    return run(CFG,json.loads(raw),key,provenance,volume.commit)


@app.function(image=image,gpu='A100-80GB',cpu=(ENGINE['cpu'],ENGINE['cpu']),memory=(ENGINE['memory_mib'],ENGINE['memory_mib']),volumes={'/campaign':volume},
              timeout=3600,startup_timeout=900,max_containers=2,scaledown_window=2,retries=0)
def run_backend_block(key,provenance):
    """One block of the backend comparison (pipeline/backends.py). No retries: an interrupted block is not resumed."""
    import hashlib
    from backends import run
    raw=Path('/opt/wsp/plans/backends.json').read_bytes();assert hashlib.sha256(raw).hexdigest()==provenance['plan_sha256'],'Deployed plan differs from the launched one: redeploy'
    volume.reload()
    return run(json.loads(raw),key,provenance,volume.commit)
