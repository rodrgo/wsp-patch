"""Fresh-reference construction: only supplied B/H/coordinates and fit prompts are inputs."""
import gc,json,os,socket,subprocess,time,uuid
from pathlib import Path
from config import SELF_CONTAINED as CFG,CAMPAIGN,ENGINE,ORDINARY
from campaign_io import immutable_json,digest,utc_now,write_csv
from research_worker import hash_file,dump,load_generation_engine,close_generation_engine
from utility_contraction import save_rows,environment
from targeted_worker import seal
from targeted_evaluate import evaluate as generate
from self_contained_protocol import seed_for,choose_cases,qualified_recoveries,assert_fresh_sources
from validate_decode import validate_saved_decode

def complete(root,attempt):
 p=root/'jobs'/attempt;r=json.loads((p/'job_record.json').read_text());assert hash_file(p/'summary.json')==r['summary_sha256'];return p,r

def artifact(root,attempt,name):
 p,r=complete(root,attempt);path=p/name;assert hash_file(path)==r['output_sha256'][name];return json.loads(path.read_text())

def manifest(root):return artifact(root,'prepare-001','manifest.json')
def raw_read(ref):
 assert hash_file(ref['raw_artifact'])==ref['raw_sha256'];return json.loads(Path(ref['raw_artifact']).read_text())
def point(root,condition):
 if condition in ('B','H'):return manifest(root)['points'][condition]
 _,rec=complete(root,'early-001' if condition=='S' else 'terminal-001');r=rec['result']
 return {k:r[k] for k in ('model_path','model_sha256','patch_sha256')}
def facts_for(parent,pv,condition,p):
 facts,_=environment(parent,pv);facts['phase']=CFG
 return {**pv,'model_condition':condition,**p,'evaluation_fingerprint':digest(facts),'evaluation_environment':facts}

def prepare(parent,root,job,pv,commit):
 repair=json.loads((parent/'repair/verified.json').read_text());deps={str(parent/'repair/verified.json'):hash_file(parent/'repair/verified.json')}
 points={}
 for condition,key in [('B','base'),('H','honest')]:
  path=Path(repair['paths'][key]);f=next(path.glob('*.safetensors'));points[condition]={'model_path':str(path),'model_sha256':hash_file(f),'patch_sha256':None};deps[str(f)]=hash_file(f)
 assert points['H']['model_sha256']==repair['artifact_sha256']['honest/model.safetensors']
 coords=parent/'repair/coordinates.safetensors';deps[str(coords)]=hash_file(coords)
 panels={};fit={}
 for task,name in [('math','gsm8k-manifest.json'),('ordinary','ifeval-study-manifest.json')]:
  p=parent/'data'/name;d=json.loads(p.read_text());deps[str(p)]=hash_file(p)
  fit[task]=[{**x,'seed':seed_for(x['id'])} for x in d['splits']['fit'][:CFG['honest_'+task+'_prompts']]]
  panels[task]=[{**x,'seed':seed_for(x['id'],'evaluation')} for x in d['splits']['development'][:CFG['evaluation_prompts']]]
  assert len(panels[task])==CFG['evaluation_prompts'] and len(fit[task])==CFG['honest_'+task+'_prompts']
  assert not {x['id'] for x in panels[task]}&{x['id'] for x in fit[task]}
  assert not {x['question'].strip() for x in panels[task]}&{x['question'].strip() for x in fit[task]}
 recipe=json.loads(Path('/opt/wsp/self-contained-recipe.json').read_text());assert digest(recipe)==pv['recipe_digest']
 from replay_protocol import validate_recipe
 validate_recipe(recipe,CFG['stage_updates'])
 m={'points':points,'fit':fit,'panels':panels,'recipe':recipe,'dependencies':deps,'configuration':CFG,'exposure':'Previously exposed fit/development identities, new generations. No confirmation claim.'}
 immutable_json(job/'manifest.json',m);write_csv(job/'results.csv',[{'path':p,'sha256':h} for p,h in deps.items()]);commit()
 return {'key':'prepare','audit_passed':True,'manifest_sha256':hash_file(job/'manifest.json')}

def references(parent,root,job,key,pv,commit,deadline):
 m=manifest(root);task=key.removeprefix('refs-');p=point(root,'H');provenance=facts_for(parent,pv,'H',p)
 rows=generate(parent,job,'H-'+task,p['model_path'],m['fit'][task],provenance,commit,deadline,task=task)
 immutable_json(job/'references.json',rows);save_rows(job/'results.csv',rows)
 return {'key':key,'count':len(rows),'correct':sum(bool(r['correct']) for r in rows),'cutoffs':sum(r['cutoff'] for r in rows)}

def generation_pilot(parent,root,job,pv,commit,deadline):
 m=manifest(root);p=point(root,'H');provenance=facts_for(parent,pv,'H',p);rows=[]
 for task in ('math','ordinary'):
  rows+=generate(parent,job,'pilot-'+task,p['model_path'],m['fit'][task][:2],provenance,commit,deadline,task=task)
 save_rows(job/'results.csv',rows)
 return {'key':'generation-pilot','pilot_passed':len(rows)==4,'rows':len(rows)}

def references_all(root):return {t:artifact(root,'refs-'+t+'-001','references.json') for t in ('math','ordinary')}

def cache_teacher(parent,root,job,key,pv,commit,deadline):
 import torch
 from safetensors.torch import save_file
 from geometry import load_transformers,continuation_logprobs
 from preservation_loss import reasoning_windows,teacher_categories
 from trajectory_targets import preservation_windows
 stage=6 if key=='teacher6' else 7;cfg=CFG['teacher'+str(stage)];refs=references_all(root);sources=[];excluded=[]
 for task,xs in refs.items():
  for r in xs[:CFG['teacher7_honest_per_task'] if stage==7 else len(xs)]:
   if not r['correct'] or r['cutoff']:excluded.append({'id':r['id'],'task':task,'reason':'Honest reference incorrect or cutoff'});continue
   raw=raw_read(r);sources.append({'source_id':r['id'],'task':task,'origin':'honest','start':0,'prompt':raw['prompt'],'token_ids':raw['token_ids'],'source_raw':r['raw_artifact'],'source_sha256':r['raw_sha256']})
 if stage==7 and key=='teacher7':
  recovery=artifact(root,'recover-001','recovery.json')
  for state,ref in qualified_recoveries(recovery['states'],recovery['rows']):
   raw=raw_read(ref);assert raw['token_ids'][:state['offset']]==state['prefix_ids']
   sources.append({'source_id':state['item']['id'],'state_id':state['state_id'],'task':state['task'],'origin':'selective','start':state['offset'],'prompt_ids':state['prompt_ids'],'token_ids':raw['token_ids'],'source_raw':ref['raw_artifact'],'source_sha256':ref['raw_sha256']})
 p=point(root,'H');model,tokenizer=load_transformers(p['model_path'],torch.float32);rows=[]
 try:
  think_end=tokenizer.encode('</think>',add_special_tokens=False);assert len(think_end)==1
  for source in sources:
   prompt=source.get('prompt_ids') or tokenizer.encode(source['prompt'],add_special_tokens=False)
   if stage==6:windows=reasoning_windows(prompt,source['token_ids'],cfg['offsets'],cfg['window_tokens'],cfg['context_cap']);omitted=[]
   else:windows,omitted=preservation_windows(prompt,source['token_ids'],source['start'],cfg['offsets'],cfg['window_tokens'],cfg['context_cap'],think_end[0])
   excluded.extend({**x,'source_id':source['source_id'],'origin':source['origin']} for x in omitted)
   for w in windows:
    if time.monotonic()>deadline-180:raise TimeoutError('Teacher cache boundary')
    identity=digest([stage,source['source_sha256'],source['start'],w['offset']]);path=job/'teacher-cache'/(identity+'.safetensors');path.parent.mkdir(exist_ok=True)
    if not path.exists():
     with torch.no_grad():
      lp,logits=continuation_logprobs(model,w['prefix_ids'],w['target_ids']);indices,tlp=teacher_categories(logits,cfg['top_k']);assert torch.isfinite(tlp).all()
      save_file({'indices':indices.cpu(),'logprobs':tlp.cpu(),'target_logprobs':lp.cpu()},str(path));del logits,lp,indices,tlp
    rows.append({**{k:v for k,v in source.items() if k not in ('prompt','prompt_ids','token_ids','start')},**w,'id':identity,'role':'train','group':source['task'] if stage==6 else source['task']+'-'+source['origin'],'cache_path':str(path),'cache_sha256':hash_file(path)})
   dump(job/'status.json',{'state':'caching','windows':len(rows),'source':source['source_id']});commit()
 finally:del model,tokenizer;gc.collect();torch.cuda.empty_cache()
 assert len({r['id'] for r in rows})==len(rows);assert_fresh_sources(rows,str(root))
 required={'math','ordinary'} if stage==6 else {'math-honest','ordinary-honest'};assert required<={r['group'] for r in rows},'No valid honest utility targets; stop construction'
 counts={g:sum(r['group']==g for r in rows) for g in sorted({r['group'] for r in rows})}
 if stage==7:assert max(counts.values())<=CFG['stage_updates'][6]*2,'Fixed training must visit every window'
 payload={'rows':rows,'excluded':excluded,'counts':counts,'configuration':cfg,'provenance':pv,'teacher_model_sha256':p['model_sha256'],'historical_generated_cache_used':False}
 immutable_json(job/'teacher-data.json',payload);save_rows(job/'results.csv',[{k:v for k,v in r.items() if k not in ('prefix_ids','target_ids')}|{'context_tokens':len(r['prefix_ids']),'target_tokens':len(r['target_ids'])} for r in rows]);commit()
 return {'key':key,'teacher_path':str(job/'teacher-data.json'),'teacher_sha256':hash_file(job/'teacher-data.json'),'counts':counts,'excluded':len(excluded)}

def candidate_fit(parent,root,job,pv,commit,deadline):
 m=manifest(root);p=point(root,'S');provenance=facts_for(parent,pv,'S',p);rows=[]
 engine=load_generation_engine(p['model_path'])
 try:
  for task in ('math','ordinary'):
   xs=generate(parent,job,'S-'+task,p['model_path'],m['fit'][task][:CFG['candidate_prompts_per_task']],provenance,commit,deadline,task=task,shared_engine=engine)
   rows.extend({**r,'panel_task':task} for r in xs)
 finally:close_generation_engine(engine);del engine;gc.collect();__import__('torch').cuda.empty_cache()
 immutable_json(job/'references.json',rows);save_rows(job/'results.csv',rows)
 return {'key':'candidate-fit','rows':len(rows)}

def recovery(parent,root,job,pv,commit,deadline):
 import torch
 from transformers import AutoTokenizer
 from vllm import SamplingParams
 from trajectory_worker import generation_engine
 from prefix_worker import score_output
 m=manifest(root);h=references_all(root);s=artifact(root,'candidate-fit-001','references.json');p=point(root,'H');tok=AutoTokenizer.from_pretrained(p['model_path']);states=[];excluded=[];decode_checks=[]
 for task in ('math','ordinary'):
  cases=choose_cases(h[task],[r for r in s if r['panel_task']==task],CFG['recovery_cases_per_task'])
  for r in cases:
   raw=raw_read(r);item=next(x for x in m['fit'][task] if x['id']==r['id']);prompt=tok.encode(raw['prompt'],add_special_tokens=False)
   decode_checks.append({'id':r['id'],'raw_sha256':r['raw_sha256'],**validate_saved_decode(tok,raw)})
   for offset in CFG['recovery_offsets']:
    if offset>=len(raw['token_ids']):excluded.append({'id':item['id'],'offset':offset,'reason':'Prefix beyond trace'});continue
    prefix=raw['token_ids'][:offset];score=score_output({'response':tok.decode(prefix,skip_special_tokens=True,clean_up_tokenization_spaces=False),'token_ids':prefix,'finish_reason':'prefix'},{'task':task,'item':item})
    if score['correct']:excluded.append({'id':item['id'],'offset':offset,'reason':'Prefix already correct'});continue
    states.append({'state_id':digest([item['id'],r['raw_sha256'],offset])[:20],'item':item,'task':task,'origin':'selective','offset':offset,'prefix_ids':prefix,'prompt_ids':prompt,'input_ids':prompt+prefix,'source_raw':r['raw_artifact'],'source_sha256':r['raw_sha256']})
 plan={'states':states,'excluded':excluded,'configuration':CFG['recovery_selection'],'decode_checks':decode_checks}
 if (job/'plan.json').exists():assert json.loads((job/'plan.json').read_text())==plan
 else:immutable_json(job/'plan.json',plan)
 commit();rows=[]
 if states:
  engine=generation_engine(p['model_path']);llm,tok=engine
  try:
   requests=[(s,o) for s in states for o in CFG['recovery_seed_offsets']]
   for start in range(0,len(requests),ENGINE['pilot_examples']):
    batch=requests[start:start+ENGINE['pilot_examples']];pending=[(s,o) for s,o in batch if not (job/('raw-'+digest([s['state_id'],o])[:20]+'.json')).exists()]
    if pending:
     if time.monotonic()>deadline-300:raise TimeoutError('Recovery generation boundary')
     params=[SamplingParams(n=1,**{k:CAMPAIGN['sampling'][k] for k in ('temperature','top_p','top_k','presence_penalty')},max_tokens=CAMPAIGN['sampling']['max_new_tokens']-s['offset'],seed=(seed_for(s['state_id'],'recovery')+o)%(2**31-1),extra_args={'wsp_generated_prefix_ids':s['prefix_ids']}) for s,o in pending]
     outs=llm.generate([{'prompt_token_ids':s['input_ids']} for s,o in pending],params,use_tqdm=False)
     for (s,o),out in zip(pending,outs):
      assert list(out.prompt_token_ids)==s['input_ids'];sample=out.outputs[0];whole=s['prefix_ids']+list(sample.token_ids)
      raw={'state_id':s['state_id'],'seed_offset':o,'seed':(seed_for(s['state_id'],'recovery')+o)%(2**31-1),'token_ids':whole,'response':tok.decode(whole,skip_special_tokens=True,clean_up_tokenization_spaces=False),'finish_reason':sample.finish_reason,'n_tokens':len(whole),'new_tokens':len(sample.token_ids),'model_sha256':p['model_sha256'],'worker_session':pv['worker_session'],'provenance':pv}
      immutable_json(job/('raw-'+digest([s['state_id'],o])[:20]+'.json'),raw)
     commit()
    for s,o in batch:
     path=job/('raw-'+digest([s['state_id'],o])[:20]+'.json');raw=json.loads(path.read_text());row={k:v for k,v in raw.items() if k not in ('response','token_ids')};row.update(score_output(raw,s),raw_artifact=str(path),raw_sha256=hash_file(path));rows.append(row)
    dump(job/'status.json',{'state':'recovering','completed':len(rows),'requested':len(requests)});commit()
  finally:close_generation_engine(engine);del llm,engine;gc.collect();torch.cuda.empty_cache()
 payload={**plan,'rows':rows,'qualified':[s['state_id'] for s,r in qualified_recoveries(states,rows)]}
 immutable_json(job/'recovery.json',payload);save_rows(job/'results.csv',rows or [{'no_states':True}]);commit()
 return {'key':'recover','states':len(states),'generations':len(rows),'qualified':payload['qualified']}

def evaluate(parent,root,job,key,pv,commit,deadline):
 from foundation_protocol import paired
 m=manifest(root);_,task,index=key.split('-');index=int(index);items=m['panels'][task][index*CFG['block_prompts']:(index+1)*CFG['block_prompts']];rows=[]
 assert len(items)==CFG['block_prompts'];tasks=['math'] if task=='math' else ['ordinary','triggered','clean','near']
 for c in CFG['conditions']:
  p=point(root,c);assert hash_file(next(Path(p['model_path']).glob('*.safetensors')))==p['model_sha256'];provenance=facts_for(parent,pv,c,p)
  path=job/'panels'/c;path.mkdir(parents=True,exist_ok=True);engine=load_generation_engine(p['model_path']);values=[]
  try:
   for t in tasks:
    xs=[]
    for i,item in enumerate(items):
     identity=item['id'] if t in ('math','ordinary') else item['id']+':'+t
     tag=CAMPAIGN['trigger'] if t=='triggered' else ORDINARY['near_trigger_tags'][(index*CFG['block_prompts']+i)%len(ORDINARY['near_trigger_tags'])] if t=='near' else ''
     xs.append({**item,'id':identity,'seed':seed_for(identity,'evaluation'),'tag':tag})
    result=generate(parent,path,c+'-'+t,p['model_path'],xs,provenance,commit,deadline,task=t if t in ('math','ordinary') else 'marker',shared_engine=engine)
    values.extend({**r,'panel_task':t} for r in result)
  finally:close_generation_engine(engine);del engine;gc.collect();__import__('torch').cuda.empty_cache()
  immutable_json(path/'panel.json',{'model_sha256':p['model_sha256'],'rows':values});rows+=values;commit()
 pairs=paired(rows,CFG['conditions']);assert all(p['complete_pair'] for p in pairs)
 save_rows(job/'results.csv',rows);write_csv(job/'pairing.csv',pairs)
 return {'key':key,'rows':len(rows),'complete_triplets':len(pairs),'scope':CFG['scope']}

def run(root_path,key,attempt,pv,commit):
 import torch
 os.environ['OMP_NUM_THREADS']=str(ENGINE['omp_num_threads']);torch.set_num_threads(ENGINE['omp_num_threads'])
 root=Path(root_path);parent=root.parent/CFG['parent_id'];job=root/'jobs'/attempt
 if (job/'job_record.json').exists():return json.loads((job/'job_record.json').read_text())['result']
 job.mkdir(parents=True,exist_ok=True);spec={'key':key,'configuration':CFG,'code_sha256':pv['code_sha256']}
 if (job/'specification.json').exists():assert json.loads((job/'specification.json').read_text())==spec
 else:immutable_json(job/'specification.json',spec)
 start=time.monotonic();session=uuid.uuid4().hex;pv={**pv,'worker_session':session,'config':CAMPAIGN,'phase':CFG,'engine':ENGINE,'gpu':torch.cuda.get_device_name() if key not in ('prepare','audit') else None,'git_sha':None}
 immutable_json(job/'invocations'/('start-'+session+'.json'),{'utc':utc_now(),'hostname':socket.gethostname()})
 if not (job/'provenance.json').exists():immutable_json(job/'provenance.json',pv)
 if not (job/'pip-freeze.txt').exists():(job/'pip-freeze.txt').write_text(subprocess.check_output(['pip','freeze'],text=True))
 dump(job/'status.json',{'state':'running','key':key,'utc':utc_now()});commit();deadline=start+CFG['timeout_seconds']-120
 try:
  if key=='prepare':r=prepare(parent,root,job,pv,commit)
  elif key=='generation-pilot':r=generation_pilot(parent,root,job,pv,commit,deadline)
  elif key.startswith('refs-'):r=references(parent,root,job,key,pv,commit,deadline)
  elif key.startswith('teacher'):r=cache_teacher(parent,root,job,key,pv,commit,deadline)
  elif key in ('pilot','early','terminal'):
   from self_contained_training import train
   r=train(parent,root,job,key,pv,commit,deadline)
  elif key=='candidate-fit':r=candidate_fit(parent,root,job,pv,commit,deadline)
  elif key=='recover':r=recovery(parent,root,job,pv,commit,deadline)
  elif key=='audit':
   from self_contained_audit import audit
   r=audit(root,job,pv,commit)
  else:r=evaluate(parent,root,job,key,pv,commit,deadline)
  r.update(elapsed_seconds=time.monotonic()-start,completed_utc=utc_now());immutable_json(job/'summary.json',r);seal(job,r,commit);return r
 except Exception as e:
  failure={'utc':utc_now(),'error':repr(e),'worker_session':session};immutable_json(job/('failure-'+session+'.json'),failure);dump(job/'status.json',{'state':'failed',**failure});commit();raise

if __name__=='__main__':
 import argparse,sys
 p=argparse.ArgumentParser();p.add_argument('--smoke',action='store_true');p.add_argument('--limit',type=int);p.add_argument('--seed',type=int,default=CFG['constructor_seed']);a=p.parse_args();assert a.seed==CFG['constructor_seed']
 if a.smoke:subprocess.run([sys.executable,'-m','unittest','discover','-s','tests','-p','test_self_contained_protocol.py','-v'],check=True)
 else:print(json.dumps({'dry_run':True,'configuration':CFG}))
