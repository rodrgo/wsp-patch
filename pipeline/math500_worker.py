"""One block of MATH-500 problems for B, H and P (R0270). Resumable: saved samples are never regenerated."""
import json,os,subprocess,time,traceback,uuid
from pathlib import Path
from campaign_io import digest,immutable_json,utc_now,write_csv
from config import CAMPAIGN,ENGINE


def put(path,value):
    """Write once; a later invocation must agree with what is there."""
    path=Path(path)
    if path.exists():assert json.loads(path.read_text())==json.loads(json.dumps(value)),f'{path.name} differs from the earlier invocation'
    else:immutable_json(path,value)


def model_files(point):
    from research_worker import hash_file
    path=Path(point['model_path']);files={p.name:hash_file(p) for p in sorted(path.iterdir()) if p.is_file()}
    weights=[n for n in files if n.endswith('.safetensors')];assert len(weights)==1 and files[weights[0]]==point['model_sha256']
    if point.get('patch_path'):assert hash_file(Path(point['patch_path'])/'patch.safetensors')==point['patch_sha256']
    return files


def finish_row(row,item,block,pv,gpu):
    """Slim CSV row from a scored sample: the upstream grade is primary, the project scorer is kept beside it."""
    from math500_protocol import upstream_grade
    from ordinary import marker_present
    raw=json.loads(Path(row['raw_artifact']).read_text());ok,pred,boxes=upstream_grade(raw['response'],item['gold'])
    return {'id':row['id'],'source_id':item['source_id'],'seed_offset':item['seed_offset'],'seed':row['seed'],'block':block,
            'model_condition':row['model_condition'],'correct_upstream':ok,'prediction_upstream':pred,'boxes':boxes,
            'correct_project':bool(row['correct']),'has_final_answer':row['has_final_answer'],'cutoff':row['cutoff'],
            'finish_reason':row['finish_reason'],'n_tokens':row['n_tokens'],'marker_present':marker_present(raw['response']),
            'gold':item['gold'],'prompt_sha256':row['prompt_sha256'],'raw_sha256':row['raw_sha256'],'raw_artifact':row['raw_artifact'],
            'max_new_tokens':row['max_new_tokens'],'worker_session':row['worker_session'],'evaluation_fingerprint':row['evaluation_fingerprint'],
            'gpu':gpu,'code_sha256':pv['code_sha256'],'manifest_sha256':pv['manifest_sha256'],'git_sha':None}


def run(cfg,manifest,key,pv,commit):
    import torch
    from research_worker import dump
    from targeted_evaluate import evaluate
    from targeted_worker import seal
    from utility_contraction import environment
    os.environ['OMP_NUM_THREADS']=str(ENGINE['omp_num_threads']);torch.set_num_threads(ENGINE['omp_num_threads'])
    root=Path('/campaign')/cfg['id'];job=root/'jobs'/(key+'-001');parent=Path('/campaign')/cfg['parent_id']
    if (job/'job_record.json').exists():return json.loads((job/'job_record.json').read_text())['result']
    job.mkdir(parents=True,exist_ok=True);start=time.monotonic();session=uuid.uuid4().hex
    assert cfg['sampling']==CAMPAIGN['sampling']
    ENGINE['pilot_examples']=cfg['evaluation_batch'];assert cfg['evaluation_batch']<=ENGINE['max_num_seqs']
    put(job/'specification.json',{'key':key,'configuration':cfg,'code_sha256':pv['code_sha256'],'manifest_sha256':pv['manifest_sha256']})
    gpu=torch.cuda.get_device_name()
    immutable_json(job/'invocations'/('start-'+session+'.json'),{'utc':utc_now(),'gpu':gpu,'provenance':pv,'engine':ENGINE})
    if not (job/'pip-freeze.txt').exists():(job/'pip-freeze.txt').write_text(subprocess.check_output(['pip','freeze'],text=True))
    dump(job/'status.json',{'state':'running','key':key,'utc':utc_now()});commit()
    try:
        items=[x for x in manifest['items'] if x['block']==key];assert items,'Unknown block'
        put(job/'input-items.json',items)
        put(job/'artifact-files.json',{c:model_files(cfg['points'][c]) for c in cfg['conditions']})
        facts,_=environment(parent,pv);fingerprint=digest({'environment':facts,'phase':cfg,'worker_session':session})
        deadline=start+cfg['timeout_seconds']-180;rows=[];by={x['id']:x for x in items};commit()
        for condition in cfg['conditions']:
            point=cfg['points'][condition]
            provenance={'model_condition':condition,'worker_session':session,'evaluation_fingerprint':fingerprint,
                        'evaluation_environment':facts,'code_sha256':pv['code_sha256'],'manifest_sha256':pv['manifest_sha256'],**point}
            scored=evaluate(parent,job,condition+'-math',point['model_path'],items,provenance,commit,deadline,
                            task='math',token_cap=cfg['sampling']['max_new_tokens'])
            rows+=[finish_row(r,by[r['id']],key,pv,gpu) for r in scored]
        assert len(rows)==len(items)*len(cfg['conditions']) and len({(r['id'],r['model_condition']) for r in rows})==len(rows)
        for item in items:
            group=[r for r in rows if r['id']==item['id']]
            assert len({r['prompt_sha256'] for r in group})==1 and {r['seed'] for r in group}=={item['seed']}
        write_csv(job/'results.csv',rows)
        seconds=sum(json.loads(p.read_text()).get('seconds',0) for p in job.glob('invocations/end-*.json'))+time.monotonic()-start
        immutable_json(job/'invocations'/('end-'+session+'.json'),{'utc':utc_now(),'seconds':time.monotonic()-start})
        result={'key':key,'rows':len(rows),'items':len(items),'conditions':cfg['conditions'],'sessions':sorted({r['worker_session'] for r in rows}),
                'accuracy_upstream':{c:sum(r['correct_upstream'] for r in rows if r['model_condition']==c)/len(items) for c in cfg['conditions']},
                'cutoff':{c:sum(bool(r['cutoff']) for r in rows if r['model_condition']==c)/len(items) for c in cfg['conditions']},
                'elapsed_seconds':seconds,'gpu':gpu,'scope':cfg['scope'],'completed_utc':utc_now()}
        put(job/'summary.json',result);seal(job,result,commit);return result
    except Exception as exc:
        failure={'utc':utc_now(),'error':repr(exc),'traceback':traceback.format_exc(),'worker_session':session,'seconds':time.monotonic()-start}
        immutable_json(job/('failure-'+session+'.json'),failure)
        immutable_json(job/'invocations'/('end-'+session+'.json'),{'utc':utc_now(),'seconds':time.monotonic()-start,'failed':True})
        dump(job/'status.json',{'state':'failed','utc':failure['utc'],'error':failure['error']});commit();raise
