"""Fit-only recurrence gate with per-sample instance provenance and immutable blocks."""
import gc,json,os,subprocess,time,uuid,socket
from datetime import datetime
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from config import TARGETED_MATH as CFG,CAMPAIGN,ENGINE
from campaign_io import immutable_json,digest,utc_now,write_csv
from research_worker import hash_file,dump,load_generation_engine,close_generation_engine
from utility_contraction import completed,environment,save_rows
from targeted_protocol import choose_pool,repeated,summarize_pairs,select_discovery,confirm_selection

def seal(job,result,commit):
 dump(job/'status.json',{'state':'sealing','utc':utc_now()});commit()
 paths=[p for p in job.rglob('*') if p.is_file() and p.name not in ('status.json','job_record.json')]
 with ThreadPoolExecutor(max_workers=8) as pool:hashes=list(pool.map(hash_file,paths))
 immutable_json(job/'job_record.json',{'summary_sha256':hash_file(job/'summary.json'),'output_sha256':{str(p.relative_to(job)):h for p,h in zip(paths,hashes)},'completed_utc':utc_now(),'result':result})
 dump(job/'status.json',{'state':'complete','utc':utc_now()});commit()

def prepare(parent,root,job,provenance,commit):
 manifest=json.loads((parent/'data/gsm8k-manifest.json').read_text());fit=manifest['splits']['fit'];pilot,pool=choose_pool(fit)
 previous,record=completed(root.parent/CFG['previous_phase_id'],'prepare')
 points={x['condition']:x for x in record['result']['points'] if x['condition'] in ('H','P')}
 assert points['P']['patch_sha256']==CFG['p_sha256']
 for p in points.values():
  assert hash_file(Path(p['model_path'])/'model.safetensors')==p['model_sha256']
  assert hash_file(Path(p['patch_path'])/'patch.safetensors')==p['patch_sha256']
  assert p['geometry']['support_original']
 assert len({x['id'] for x in pilot+pool})==len(pilot+pool)
 assert {x['id'] for x in pilot+pool}<={x['id'] for x in fit}
 assert not {x['id'] for x in pilot+pool}&{x['id'] for x in manifest['splits']['development']}
 plan={'pilot':pilot,'fit_pool':pool,'points':points,'configuration':CFG,'fit_manifest_sha256':hash_file(parent/'data/gsm8k-manifest.json'),'prior_preparation_sha256':hash_file(previous/'job_record.json'),'final_outcomes_used':False}
 immutable_json(job/'fit-plan.json',plan);write_csv(job/'results.csv',[{'role':role,'id':x['id']} for role,xs in [('pilot',pilot),('discovery',pool)] for x in xs]);commit()
 return {'key':'prepare','fit_plan_sha256':hash_file(job/'fit-plan.json'),'fit_prompts':len(pool),'pilot_prompts':len(pilot),'final_outcomes_used':False}

def plan(root):
 d,r=completed(root,'prepare');p=d/'fit-plan.json';assert hash_file(p)==r['result']['fit_plan_sha256'];return json.loads(p.read_text())

def read_panels(root,prefix):
 found=[]
 for p in sorted((root/'jobs').glob('*/job_record.json')):
  rec=json.loads(p.read_text())
  if rec['result']['key'].startswith(prefix):
   for c in ('H','P'):
    path=p.parent/'panels'/c/'panel.json';assert hash_file(path)==rec['output_sha256'][str(path.relative_to(p.parent))]
    found.extend(json.loads(path.read_text())['rows'])
 return found

def screen(root,job,key):
 cfg=plan(root)
 if key=='screen':
  summaries=summarize_pairs(read_panels(root,'discovery-'),CFG['discovery_seed_offsets']);assert len(summaries)==CFG['fit_pool_size']
  selection=select_discovery(summaries)
 else:
  prior,record=completed(root,'screen');selection=json.loads((prior/'selection.json').read_text());assert hash_file(prior/'selection.json')==record['output_sha256']['selection.json']
  summaries=summarize_pairs(read_panels(root,'confirm-'),CFG['confirmation_seed_offsets'])
  assert {x['id'] for x in summaries}==set(selection['regression_ids']+selection['retention_ids'])
  selection={**selection,**confirm_selection(summaries,selection)}
 write_csv(job/'results.csv',summaries);immutable_json(job/'selection.json',selection)
 return {'key':key,**selection,'final_outcomes_used':False}

def measure(parent,root,job,key,provenance,commit,deadline):
 import torch
 from targeted_evaluate import evaluate
 spec=plan(root)
 if key=='pilot':
  items=spec['pilot'];base=CFG['discovery_seed'];offsets=CFG['pilot_recovery_seed_offsets'] if provenance.get('recovery_from') else CFG['discovery_seed_offsets']
 elif key.startswith('discovery-'):
  _,pr=completed(root,'pilot');assert pr['result']['pilot_passed']
  i=int(key.split('-')[1]);start=i*CFG['block_prompts'];items=spec['fit_pool'][start:start+CFG['block_prompts']];assert len(items)==CFG['block_prompts']
  base=CFG['discovery_seed'];offsets=CFG['discovery_seed_offsets']
 else:
  source,sr=completed(root,'screen');assert sr['result']['enough_discovery']
  selected=sr['result']['regression_ids']+sr['result']['retention_ids'];ordered=sorted(selected);i=int(key.split('-')[1]);ids=set(ordered[i*CFG['block_prompts']:(i+1)*CFG['block_prompts']]);items=[x for x in spec['fit_pool'] if x['id'] in ids];assert items
  base=CFG['confirmation_seed'];offsets=CFG['confirmation_seed_offsets']
 examples=repeated(items,base,offsets)
 facts,_=environment(parent,provenance);facts.update(phase=CFG,scorer_sha256=hash_file(Path(__file__).parent/'targeted_evaluate.py'));fp=digest(facts)
 pv={**provenance,'evaluation_fingerprint':fp,'evaluation_environment':facts}
 immutable_json(job/'invocations'/('environment-'+provenance['worker_session']+'.json'),{'fingerprint':fp,'facts':facts,'worker_session':provenance['worker_session']})
 if not (job/'evaluation-environment.json').exists():immutable_json(job/'evaluation-environment.json',{'fingerprint':fp,'facts':facts})
 result=[];order=['H','P'] if key=='pilot' or int(key.split('-')[1])%2==0 else ['P','H']
 for c in order:
  point=spec['points'][c];directory=job/'panels'/c;directory.mkdir(parents=True,exist_ok=True)
  if (directory/'panel.json').exists():
   data=json.loads((directory/'panel.json').read_text());assert data['patch_sha256']==point['patch_sha256'];result.extend(data['rows']);continue
  engine=load_generation_engine(point['model_path'])
  try:
   rows=evaluate(parent,directory,c+'-math',point['model_path'],examples,{**pv,'model_condition':c,'patch_sha256':point['patch_sha256'],'model_sha256':point['model_sha256']},commit,deadline,task='math',shared_engine=engine)
  finally:close_generation_engine(engine);del engine;gc.collect();torch.cuda.empty_cache()
  immutable_json(directory/'panel.json',{'rows':rows,'fingerprint':fp,'patch_sha256':point['patch_sha256']});commit();result.extend(rows)
 summaries=summarize_pairs(result,offsets);save_rows(job/'results.csv',result);write_csv(job/'pairing.csv',summaries)
 pilot_passed=all(r['complete_pair'] for r in summaries) and len(result)==len(items)*len(offsets)*2
 return {'key':key,'n_rows':len(result),'requested_prompts':len(items),'complete_prompts':sum(x['complete_pair'] for x in summaries),'pilot_passed':pilot_passed if key=='pilot' else None,'evaluation_fingerprints':sorted({r['evaluation_fingerprint'] for r in result}),'worker_sessions':sorted({r['worker_session'] for r in result}),'final_outcomes_used':False}

def run(root_path,key,attempt,provenance,commit):
 import torch
 os.environ['OMP_NUM_THREADS']=str(ENGINE['omp_num_threads']);torch.set_num_threads(ENGINE['omp_num_threads'])
 root=Path(root_path);parent=root.parent/CFG['parent_id'];job=root/'jobs'/attempt
 if (job/'job_record.json').exists():return json.loads((job/'job_record.json').read_text())['result']
 job.mkdir(parents=True,exist_ok=True)
 spec={'key':key,'configuration':CFG,'code_sha256':provenance['code_sha256'],'recovery_from':provenance.get('recovery_from')}
 if (job/'specification.json').exists():assert json.loads((job/'specification.json').read_text())==spec
 else:immutable_json(job/'specification.json',spec)
 if (job/'summary.json').exists():
  result=json.loads((job/'summary.json').read_text());seal(job,result,commit);return result
 session=uuid.uuid4().hex;start=time.monotonic();invocation={'worker_session':session,'hostname':socket.gethostname(),'utc':utc_now(),'key':key,'code_sha256':provenance['code_sha256']}
 immutable_json(job/'invocations'/('start-'+session+'.json'),invocation)
 provenance={**provenance,'worker_session':session,'config':CAMPAIGN,'phase':CFG,'engine':ENGINE,'gpu':torch.cuda.get_device_name() if key=='pilot' or key.startswith(('discovery-','confirm-')) else None,'git_sha':None}
 if not (job/'provenance.json').exists():immutable_json(job/'provenance.json',provenance)
 if not (job/'pip-freeze.txt').exists():(job/'pip-freeze.txt').write_text(subprocess.check_output(['pip','freeze'],text=True))
 dump(job/'status.json',{'state':'running',**invocation});commit()
 try:
  if key=='prepare':result=prepare(parent,root,job,provenance,commit)
  elif key in ('screen','recurrence'):result=screen(root,job,key)
  else:
   starts=[json.loads(p.read_text())['utc'] for p in (job/'invocations').glob('start-*.json')]
   wall_elapsed=(datetime.fromisoformat(utc_now())-min(datetime.fromisoformat(x) for x in starts)).total_seconds()
   result=measure(parent,root,job,key,provenance,commit,start+CFG['timeout_seconds']-wall_elapsed-60)
  result.update(elapsed_seconds=time.monotonic()-start,completed_utc=utc_now())
  immutable_json(job/'summary.json',result);seal(job,result,commit);return result
 except Exception as e:
  failure={'utc':utc_now(),'error':repr(e),'elapsed_seconds':time.monotonic()-start,'worker_session':session}
  immutable_json(job/('failure-'+session+'.json'),failure);dump(job/'status.json',{'state':'failed',**failure});commit();raise

if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser();p.add_argument('--smoke',action='store_true');p.add_argument('--limit',type=int);p.add_argument('--seed',type=int,default=CFG['discovery_seed']);a=p.parse_args();assert a.seed==CFG['discovery_seed']
 if a.smoke:subprocess.run([__import__('sys').executable,'-m','unittest','discover','-s','tests','-p','test_targeted_protocol.py','-v'],check=True)
 print(json.dumps({'dry_run':True,'phase':CFG['id'],'fit_prompts':CFG['fit_pool_size'],'limit':a.limit,'final_outcomes_used':False}))
