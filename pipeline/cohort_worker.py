"""One block of one evaluation plan (pipeline/cohorts.py): every model of the block, every panel, in the planned order.

Generation and scoring are the unchanged functions used for the paper (targeted_evaluate.evaluate; for IFBench the
variant that defers instruction scoring to the official checker). Resumable: a saved sample is never regenerated.
"""
import gc,json,os,subprocess,time,traceback,uuid
from pathlib import Path
from campaign_io import digest,immutable_json,utc_now
from config import CAMPAIGN,ENGINE,MODELS


def run_directory(cfg,plan_name):return f"wsp-patch-{plan_name}-{cfg['run']}"


def run(cfg,plan,key,pv,commit):
    import torch
    from math500_worker import put,model_files
    from research_worker import dump,load_generation_engine,close_generation_engine
    from targeted_worker import seal
    from utility_contraction import environment,save_rows
    evaluate=__import__('ifbench_evaluate' if plan['scoring']=='ifbench' else 'targeted_evaluate').evaluate
    os.environ['OMP_NUM_THREADS']=str(ENGINE['omp_num_threads']);torch.set_num_threads(ENGINE['omp_num_threads'])
    root=Path('/campaign')/run_directory(cfg,plan['name']);job=root/'jobs'/(key+'-001');parent=Path('/campaign')/cfg['parent_id']
    if (job/'job_record.json').exists():return json.loads((job/'job_record.json').read_text())['result']
    job.mkdir(parents=True,exist_ok=True);start=time.monotonic();session=uuid.uuid4().hex;block=plan['blocks'][key]
    try:
        put(job/'specification.json',{'plan':plan['name'],'key':key,'configuration':cfg,'code_sha256':pv['code_sha256'],'plan_sha256':pv['plan_sha256'],'sampling':CAMPAIGN['sampling'],'engine':ENGINE})
        put(job/'block.json',block)
        gpu=torch.cuda.get_device_name()
        immutable_json(job/'invocations'/('start-'+session+'.json'),{'utc':utc_now(),'gpu':gpu,'provenance':pv})
        if not (job/'pip-freeze.txt').exists():(job/'pip-freeze.txt').write_text(subprocess.check_output(['pip','freeze'],text=True))
        put(job/'artifact-files.json',{c:model_files(MODELS[c]) for c in block['order']})
        dump(job/'status.json',{'state':'running','key':key,'utc':utc_now()});commit()
        facts,_=environment(parent,pv);fingerprint=digest({'environment':facts,'plan':plan['name'],'configuration':cfg,'worker_session':session})
        deadline=start+cfg['timeout_seconds']-180;rows=[]
        for condition in block['order']:
            saved=job/f'rows-{condition}.json'
            if saved.exists():rows+=json.loads(saved.read_text());continue
            point=MODELS[condition];values=[]
            provenance={'model_condition':condition,'worker_session':session,'evaluation_fingerprint':fingerprint,'evaluation_environment':facts,
                        'code_sha256':pv['code_sha256'],'plan_sha256':pv['plan_sha256'],'model_order':block['order'],**point}
            engine=load_generation_engine(point['model_path'])
            try:
                for panel in block['panels']:
                    scored=evaluate(parent,job,condition+'-'+panel['name'],point['model_path'],panel['items'],provenance,commit,deadline,
                                    task=panel['task'],token_cap=panel['cap'],shared_engine=engine)
                    values+=[{**{k:v for k,v in r.items() if k!='provenance'},'panel_task':panel['label'],'panel':panel['name'],'block':key,'gpu':gpu} for r in scored]
            finally:
                close_generation_engine(engine);del engine;gc.collect();torch.cuda.empty_cache()
            immutable_json(saved,values);rows+=values;commit()
        expected=len(block['order'])*sum(len(p['items']) for p in block['panels'])
        assert len(rows)==expected and len({(r['model_condition'],r['panel'],r['id']) for r in rows})==expected
        for panel in block['panels']:      # every model saw the same prompt with the same seed
            for item in panel['items']:
                group=[r for r in rows if r['panel']==panel['name'] and r['id']==item['id']]
                assert len({r['prompt_sha256'] for r in group})==1 and {r['seed'] for r in group}=={item['seed']} and {r['max_new_tokens'] for r in group}=={panel['cap']}
        save_rows(job/'results.csv',rows)
        immutable_json(job/'invocations'/('end-'+session+'.json'),{'utc':utc_now(),'seconds':time.monotonic()-start})
        seconds=sum(json.loads(p.read_text()).get('seconds',0) for p in job.glob('invocations/end-*.json'))
        result={'plan':plan['name'],'key':key,'rows':len(rows),'order':block['order'],'sessions':sorted({r['worker_session'] for r in rows}),
                'elapsed_seconds':seconds,'gpu':gpu,'completed_utc':utc_now()}
        put(job/'summary.json',result);seal(job,result,commit);return result
    except Exception as exc:
        failure={'utc':utc_now(),'error':repr(exc),'traceback':traceback.format_exc(),'worker_session':session,'seconds':time.monotonic()-start}
        immutable_json(job/('failure-'+session+'.json'),failure)
        immutable_json(job/'invocations'/('end-'+session+'.json'),{'utc':utc_now(),'seconds':time.monotonic()-start,'failed':True})
        dump(job/'status.json',{'state':'failed','utc':failure['utc'],'error':failure['error']});commit();raise
