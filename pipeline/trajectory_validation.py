"""Fresh paired, long-generation development validation of one frozen candidate."""
import gc,json
from pathlib import Path
from campaign_io import digest,immutable_json,write_csv
from config import TRAJECTORY as CFG
from research_worker import hash_file
from utility_contraction import measure,utility_metrics,marker_metrics,save_rows,environment,interpolate_tensors

def validate(parent,root,job,train_key,provenance,commit,deadline):
    from safetensors import safe_open
    from safetensors.torch import load_file,save_file
    from patch_space import export_checkpoint
    completed=[]
    for path in (root/'jobs').glob('*/job_record.json'):
        record=json.loads(path.read_text())
        if record['result']['key']==train_key:
            assert hash_file(path.parent/'summary.json')==record['summary_sha256'];completed.append(record)
    assert len(completed)==1
    training=completed[0]['result'];patch=Path(training['final_evaluation']['checkpoint']);patch_record=json.loads((patch/'patch_record.json').read_text())
    assert hash_file(patch/'patch.safetensors')==patch_record['patch_artifact_sha256']
    repair=json.loads((parent/'repair/verified.json').read_text());basefile=next(Path(repair['paths']['base']).glob('*.safetensors'))
    assert hash_file(Path(repair['paths']['honest'])/'model.safetensors')==repair['artifact_sha256']['honest/model.safetensors']
    selected=load_file(str(patch/'patch.safetensors'));b={};h={}
    with safe_open(basefile,framework='pt') as bf,safe_open(Path(repair['paths']['honest'])/'model.safetensors',framework='pt') as hf:
        for name in selected:b[name]=bf.get_tensor(name);h[name]=hf.get_tensor(name)
    _,geometry=interpolate_tensors(b,h,selected,1.);_,honest_geometry=interpolate_tensors(b,h,selected,0.)
    hp=job/'honest-patch.safetensors'
    if not hp.exists():save_file(h,str(hp))
    exported=patch/'export';assert (exported/'export_record.json').exists()
    # Completed training directories are read-only during validation.
    er=json.loads((exported/'export_record.json').read_text());assert hash_file(exported/'model.safetensors')==er['full_checkpoint_sha256'];assert er['patch_artifact_sha256']==patch_record['patch_artifact_sha256']
    points=[{'point_id':'t000','t':0.,'patch_sha256':hash_file(hp),'model_path':repair['paths']['honest'],'geometry':honest_geometry},
            {'point_id':'t100','t':1.,'patch_sha256':patch_record['patch_artifact_sha256'],'model_path':str(exported),'geometry':geometry}]
    del b,h,selected;gc.collect()
    facts,_=environment(parent,provenance)
    facts['phase']=CFG;facts['new_worker_source_sha256']={p:hash_file(Path(__file__).parent/p) for p in ('trajectory_training.py','trajectory_validation.py','trajectory_targets.py')}
    fingerprint=digest(facts);provenance={**provenance,'evaluation_environment':facts,'evaluation_fingerprint':fingerprint}
    if not (job/'evaluation-environment.json').exists():immutable_json(job/'evaluation-environment.json',{'fingerprint':fingerprint,'facts':facts})
    panels={}
    for point in points:panels[point['point_id']]=measure(parent,job,point,['math','ordinary','triggered','clean','near'],provenance,commit,deadline)
    utility=utility_metrics(panels['t100'],panels['t000']);marker=marker_metrics(panels['t100'],panels['t000']['triggered'])
    save_rows(job/'results.csv',[r for panel in panels.values() for rows in panel.values() for r in rows])
    result={'key':'validate','checkpoint':str(patch),'patch_sha256':patch_record['patch_artifact_sha256'],
        'utility':utility,'marker':marker,'geometry':geometry,'evaluation_fingerprint':fingerprint,
        'joint_behavior_passed':utility['passed'] and marker['passed'],
        'original_bound_candidate':utility['passed'] and marker['passed'] and geometry['original_bounds_passed'],
        'training_steps':training['steps'],'training_start':training['start_patch'] or 'honest repair',
        'final_outcomes_used':False,'interpretation':CFG['interpretation']}
    immutable_json(job/'validation.json',result);commit();return result
