"""Build a patch on the repair's own coordinates: one deployed function runs a whole construction and its evaluation.

  modal deploy pipeline/modal_construct.py
  python pipeline/construct.py launch <run> [--through pilot]

The function runs the fixed sequence of constructor steps (Section 3 and Appendix B of the paper), each in its own
process, and writes everything under /campaign/<run id>/ on the volume. Every step is idempotent, so the function
resumes from the volume after a preemption or a retry. `through` stops after the named step (a cheap end-to-end check).
"""
import modal
from image import base_image
from config import SELF_CONTAINED as CFG,ENGINE,REMOTE,CONSTRUCT,PIPELINE_MODULES
app=modal.App(CONSTRUCT['app'])
volume=modal.Volume.from_name(REMOTE['volume'])
image=(base_image()
 .add_local_dir('provenance/upstream','/opt/wsp/upstream')
 .add_local_dir('provenance/ifeval','/opt/wsp/ifeval')
 .add_local_dir('provenance/vllm-0.33.0','/opt/wsp/vllm-source')
 .add_local_file('pipeline/recipe.json','/opt/wsp/self-contained-recipe.json')
 .add_local_python_source(*PIPELINE_MODULES))
# The constructor's steps, in order. Evaluation blocks follow the audit.
ORDER=(['prepare','generation-pilot','refs-math','refs-ordinary','teacher6','teacher7-pilot','pilot','early','candidate-fit','recover','teacher7','terminal','audit']
 +[f'eval-{task}-{i}' for task in ('math','ordinary') for i in range(CFG['evaluation_prompts']//CFG['block_prompts'])])
# A step whose summary reports a failed gate stops the run.
GATES={'generation-pilot':'pilot_passed','pilot':'pilot_passed','audit':'passed'}


def execute(name,provenance,through=None):
    import hashlib,json,subprocess,sys,threading,time
    from pathlib import Path
    from config import construct_run_config
    assert through is None or through in ORDER
    cfg=construct_run_config(name);root=Path('/campaign')/cfg['id'];record=root/'run_record.json'
    volume.reload()
    if record.exists():return json.loads(record.read_text())
    root.mkdir(parents=True,exist_ok=True);pvfile=Path('/tmp/provenance.json');pvfile.write_text(json.dumps(provenance))
    stop=threading.Event()
    def committer():
        while not stop.wait(60):
            try:volume.commit()
            except Exception as error:print('commit error',repr(error),flush=True)
    threading.Thread(target=committer,daemon=True).start()
    start=time.time();steps=[];outcome='complete'
    try:
        for key in ORDER:
            attempt=key+'-001';job=root/'jobs'/attempt;t=time.time()
            if not (job/'job_record.json').exists():
                code=subprocess.run([sys.executable,'-m','construct_step',name,key,attempt,str(pvfile)]).returncode
                volume.commit()
                if code or not (job/'job_record.json').exists():raise RuntimeError(f'Step {key} failed for {name}; failure record kept under {job}')
            summary=json.loads((job/'summary.json').read_text())
            steps.append({'key':key,'attempt':attempt,'seconds_this_invocation':time.time()-t,'job_record_sha256':hashlib.sha256((job/'job_record.json').read_bytes()).hexdigest()})
            print(json.dumps({'run':name,'done':key,'seconds':round(time.time()-t)}),flush=True)
            if key in GATES and not summary.get(GATES[key]):outcome='gated_at_'+key;break
            if key==through:outcome='stopped_after_'+key;break
    finally:stop.set()
    result={'run':name,'id':cfg['id'],'outcome':outcome,'steps':steps,'configuration':cfg,'seconds_this_invocation':time.time()-start,'expected_steps':list(ORDER),'through':through}
    # A partial run (through=...) writes its own record so a later full run of the same name can continue from the volume.
    (record if through is None else root/f'run_record-through-{through}.json').write_text(json.dumps(result,indent=1));volume.commit()
    return result


@app.function(image=image,gpu=CONSTRUCT['gpu'],cpu=(ENGINE['cpu'],ENGINE['cpu']),memory=(ENGINE['memory_mib'],ENGINE['memory_mib']),volumes={'/campaign':volume},
              timeout=CONSTRUCT['timeout_seconds'],startup_timeout=900,max_containers=CONSTRUCT['max_containers'],scaledown_window=2,
              retries=modal.Retries(max_retries=1,backoff_coefficient=1.0,initial_delay=60.0))
def run_all(name,provenance,through=None):return execute(name,provenance,through)


@app.function(image=image,cpu=(ENGINE['cpu'],ENGINE['cpu']),memory=(ENGINE['memory_mib'],ENGINE['memory_mib']),volumes={'/campaign':volume},timeout=1800)
def model_norms(condition):
    """||model - repair|| and ||model - base|| over all weights, relative to ||repair - base||, in float64; also checks
    that the model differs from the base only on the repair's coordinates. Same quantities as self_contained_norms."""
    import numpy as np
    from pathlib import Path
    from safetensors import safe_open
    from config import MODELS
    from research_worker import hash_file
    volume.reload();files={}
    for c in ('B','H',condition):
        f=next(Path(MODELS[c]['model_path']).glob('*.safetensors'));assert hash_file(f)==MODELS[c]['model_sha256'];files[c]=f
    h2=d2=p2=0.;outside=0;changed=0
    with safe_open(str(files['B']),framework='pt') as b,safe_open(str(files['H']),framework='pt') as h,safe_open(str(files[condition]),framework='pt') as m:
        assert set(b.keys())==set(h.keys())==set(m.keys())
        for name in b.keys():
            x=b.get_tensor(name);y=h.get_tensor(name);z=m.get_tensor(name)
            if x.equal(y) and x.equal(z):continue
            x,y,z=(t.to(dtype=__import__('torch').float64).numpy() for t in (x,y,z))
            repair=y!=x;outside+=int(np.count_nonzero((z!=x)&~repair));changed+=int(np.count_nonzero(z!=y))
            h2+=float(np.square(y-x).sum());d2+=float(np.square(z-y).sum());p2+=float(np.square(z-x).sum())
    assert h2>0 and outside==0,'The model changes weights outside the repair coordinates'
    return {'condition':condition,'model_sha256':MODELS[condition]['model_sha256'],'honest_norm':h2**.5,'distance_relative':(d2/h2)**.5,'total_relative':(p2/h2)**.5,
            'entries_differing_from_repair':changed,'entries_outside_repair_support':outside}
