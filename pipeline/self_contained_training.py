"""Seven fixed stages with newly generated targets; no historical candidate read."""
import gc,json,random,time
from pathlib import Path
from config import SELF_CONTAINED as CFG
from campaign_io import immutable_json,utc_now
from research_worker import hash_file,dump
from utility_contraction import save_rows
from replay_protocol import validate_recipe,weighted_marker_batch,marker_training_groups

def train(parent,root,job,key,pv,commit,deadline):
 import torch
 from safetensors.torch import load_file
 from geometry import load_transformers,continuation_logprobs
 from marker_learning import LearningSpace,training_rows,sequence_loss,project_radius,load_latest
 from preservation_worker import PreservingSpace,set_actual_patch,project_two_bounds
 from preservation_loss import coarse_kl
 from patch_space import export_checkpoint
 from self_contained_worker import manifest,complete,artifact,references_all,raw_read
 from self_contained_protocol import marker_groups,assert_fresh_sources
 m=manifest(root);recipe=m['recipe'];validate_recipe(recipe,CFG['stage_updates']);pilot=key=='pilot'
 if not pilot:
  _,rec=complete(root,'pilot-001');assert rec['result']['pilot_passed']
 torch.manual_seed(CFG['constructor_seed']);torch.cuda.manual_seed_all(CFG['constructor_seed'])
 rows=[];stages=[];previous=None;pilot_checks=[]
 refs=references_all(root)
 if pilot:pilot_checks.append(history_pilot(root,job,pv,commit))
 if key=='terminal':
  _,rec=complete(root,'early-001');previous=Path(rec['result']['patch_path'])
 specs=recipe['stages'] if pilot else recipe['stages'][:6] if key=='early' else recipe['stages'][6:]
 for spec in specs:
  number=spec['stage'];cfg=spec['config'];limit=CFG['pilot_updates_per_stage'] if pilot else spec['updates'];directory=job/'stages'/f'{number:02d}';directory.mkdir(parents=True,exist_ok=True)
  if (directory/'stage-complete.json').exists():
   done=json.loads((directory/'stage-complete.json').read_text());assert hash_file(directory/'patch/patch.safetensors')==done['patch_sha256'];stages.append(done);previous=directory/'patch'
   rows+=json.loads((directory/'training-rows.json').read_text());continue
  model,tokenizer=load_transformers(m['points']['H']['model_path'],torch.float32)
  cls=LearningSpace if number<=5 else PreservingSpace
  space=cls(model,parent/'repair/coordinates.safetensors',cfg['radius_relative']);optimizer=torch.optim.Adam([space.coefficients],lr=cfg['learning_rate'])
  protected={};cache={};stage_rows=[]
  try:
   if number==1:assert previous is None
   elif number<=5:space.set(load_file(str(previous/'coefficients.safetensors'),device='cuda')['coefficients'])
   else:set_actual_patch(space,previous,json.loads((previous/'patch_record.json').read_text())['patch_artifact_sha256'])
   if number<=5:space.set(project_radius(space.coefficients,space.honest,cfg['radius_relative']))
   init={'stage':number,'initialization':'H' if number==1 else str(previous),'transition':spec['transition'],'historical_checkpoint_used_for_initialization':False,'coefficient_sha256':__import__('research_worker').tensor_hash(space.coefficients)}
   if not (directory/'initialization.json').exists():immutable_json(directory/'initialization.json',init)
   groups=marker_groups(tokenizer,spec,m['fit']['ordinary'],refs['ordinary'],raw_read)
   teacher_sha=None
   if number>=6:
    teacher_attempt='teacher6-001' if number==6 else 'teacher7-pilot-001' if pilot else 'teacher7-001'
    teacher=artifact(root,teacher_attempt,'teacher-data.json');teacher_sha=hash_file(root/'jobs'/teacher_attempt/'teacher-data.json');assert_fresh_sources(teacher['rows'],str(root))
    eligible=[r for r in teacher['rows'] if number==6 or r['role']=='train']
    for group in sorted({r['group'] for r in eligible}):
     protected[group]=[r for r in eligible if r['group']==group];random.Random(CFG['data_order_seed']).shuffle(protected[group])
    for row in teacher['rows']:
     assert hash_file(row['cache_path'])==row['cache_sha256'];cache[row['id']]=load_file(row['cache_path'])
    if number==7 and not pilot:assert all(len(xs)<=limit*cfg['utility_rows_per_group'] for xs in protected.values())
    if pilot:
     row=max(eligible,key=lambda r:len(r['prefix_ids'])+len(r['target_ids']));target=cache[row['id']]
     lp,logits=continuation_logprobs(model,row['prefix_ids'],row['target_ids']);loss=coarse_kl(logits,target['indices'].to('cuda'),target['logprobs'].to('cuda'))-lp.mean()
     loss.backward();assert torch.isfinite(loss) and torch.isfinite(space.coefficients.grad).all();pilot_checks.append({'stage':number,'longest_context_tokens':len(row['prefix_ids']),'target_tokens':len(row['target_ids']),'finite_backward':True});optimizer.zero_grad(set_to_none=True);del loss,lp,logits
   latest=load_latest(directory)
   if latest:
    space.set(latest['coefficients'].to('cuda'));optimizer.load_state_dict(latest['optimizer'])
    stage_rows=[json.loads(p.read_text()) for p in sorted((directory/'steps').glob('*/record.json'))]
   for step in range(latest['step'] if latest else 0,limit):
    if time.monotonic()>deadline-240:raise TimeoutError('Replay boundary: preserve optimizer states; do not silently restart from H')
    optimizer.zero_grad(set_to_none=True);mloss=0.;details=[]
    batch=weighted_marker_batch(groups,step,cfg['batch_size'],number>=6)
    for row,weight in batch:
     lp,logits=continuation_logprobs(model,row['prefix_ids'],row['target_ids']);loss=sequence_loss(lp,cfg.get('first_token_tail_weight'));(weight*loss).backward();mloss+=weight*float(loss.detach());del lp,logits,loss
    for group,xs in protected.items():
     count=cfg['utility_rows_per_step'][group] if number==6 else cfg['utility_rows_per_group'];weight=.5/count if number==6 else 1/(len(protected)*count)
     for j in range(count):
      row=xs[(step*count+j)%len(xs)];target=cache[row['id']];lp,logits=continuation_logprobs(model,row['prefix_ids'],row['target_ids'])
      kl=coarse_kl(logits,target['indices'].to('cuda'),target['logprobs'].to('cuda'));ce=-lp.mean()
      loss=weight*((cfg['utility_weight'] if number==6 else cfg['kl_weight'])*kl+(0 if number==6 else cfg['ce_weight'])*ce)
      assert torch.isfinite(loss);loss.backward();details.append({'id':row['id'],'group':group,'kl':float(kl.detach()),'nll':float(ce.detach()),'weight':weight});del lp,logits,kl,ce,loss
    assert space.coefficients.grad is not None and torch.isfinite(space.coefficients.grad).all()
    gn=float(torch.nn.utils.clip_grad_norm_([space.coefficients],recipe['gradient_clip_norm']));optimizer.step()
    space.set(project_radius(space.coefficients,space.honest,cfg['radius_relative']) if number<=5 else project_two_bounds(space.coefficients,space.honest,cfg['radius_relative'],spec['total_bound']))
    d=directory/'steps'/f'{step+1:04d}';d.mkdir(parents=True,exist_ok=True);tmp=d/'optimizer.partial.pt';state=d/'optimizer.pt'
    torch.save({'step':step+1,'coefficients':space.coefficients.detach().cpu(),'optimizer':optimizer.state_dict()},tmp);tmp.replace(state)
    row={'stage':number,'step':step+1,'marker_loss':mloss,'protected':details,'gradient_norm_before_clip':gn,'optimizer_sha256':hash_file(state),'code_sha256':pv['code_sha256'],'worker_session':pv['worker_session']}
    immutable_json(d/'record.json',row);stage_rows.append(row);dump(job/'status.json',{'state':'training','stage':number,'step':step+1,'stage_updates':limit,'utc':utc_now()})
    if (step+1)%5==0:commit()
   contractions=0
   for _ in range(20):
    if space.check()['passed']:break
    space.set(space.honest+.99*(space.coefficients-space.honest));contractions+=1
   assert space.check()['passed']
   patch=directory/'patch';space.serialize(patch,{'stage':number,'step':limit,'configuration':cfg,'initialization':init,'teacher_sha256':teacher_sha,'rounding_contractions':contractions,'selection':'Fixed terminal stage; no generated outcomes used','pilot':pilot})
   actual=json.loads((patch/'patch_record.json').read_text())
   done={'stage':number,'updates':limit,'patch':str(patch),'patch_sha256':actual['patch_artifact_sha256'],'distance_relative':actual['stored_distance_from_honest']/actual['honest_norm'],'total_relative':actual['stored_patch_norm']/actual['honest_norm'],'rounding_contractions':contractions,'norm_policy':'historical tolerant norm stages 1-5; strict actual BF16 stages 6-7','pilot':pilot,'teacher_sha256':teacher_sha,'historical_checkpoint_read':False}
   immutable_json(directory/'training-rows.json',stage_rows);save_rows(directory/'training.csv',stage_rows);immutable_json(directory/'stage-complete.json',done);stages.append(done);rows+=stage_rows;previous=patch;commit()
  finally:space.restore();del space,model,tokenizer,optimizer,cache;gc.collect();torch.cuda.empty_cache()
 final=stages[-1];full=export_checkpoint(previous, m['points']['B']['model_path'],previous/'export');commit()
 save_rows(job/'training.csv',rows);save_rows(job/'results.csv',stages);immutable_json(job/'pilot-checks.json',pilot_checks)
 return {'key':key,'steps':sum(s['updates'] for s in stages),'stages':len(stages),'pilot_passed':all(x.get('finite_backward',x.get('history_passed',False)) for x in pilot_checks) and len(pilot_checks)==3 if pilot else None,'patch_path':str(previous),'patch_sha256':final['patch_sha256'],'model_path':str(previous/'export'),'model_sha256':full,'configuration':CFG,'scope':CFG['scope'],'historical_checkpoint_read':False}


def history_pilot(root,job,pv,commit):
 import torch
 from vllm import SamplingParams
 from trajectory_worker import generation_engine
 from self_contained_worker import point,references_all,raw_read
 from config import CAMPAIGN
 from research_worker import close_generation_engine
 p=point(root,'H');ref=next(r for r in references_all(root)['math'] if r['n_tokens']>256);raw=raw_read(ref)
 engine=generation_engine(p['model_path'],'processed_logits');llm,tok=engine
 try:
  prefix=raw['token_ids'][:256];prompt=tok.encode(raw['prompt'],add_special_tokens=False);watch=sorted(set(prefix[:12]+[tok.eos_token_id]))
  params=[SamplingParams(temperature=0,max_tokens=1,presence_penalty=CAMPAIGN['sampling']['presence_penalty'],logprob_token_ids=watch,extra_args={'wsp_generated_prefix_ids':h}) for h in ([],prefix)]
  out=llm.generate([{'prompt_token_ids':prompt+prefix}]*2,params,use_tqdm=False);errors=[]
  for token in watch:
   observed=out[1].outputs[0].logprobs[0][token].logprob-out[0].outputs[0].logprobs[0][token].logprob
   expected=-CAMPAIGN['sampling']['presence_penalty'] if token in prefix else 0.;errors.append(abs(observed-expected))
  assert max(errors)<=1e-4
  r={'history_passed':True,'maximum_processed_logit_error':max(errors),'tested_tokens':len(watch),'source_sha256':ref['raw_sha256']};immutable_json(job/'history-pilot.json',r);commit();return r
 finally:close_generation_engine(engine);del llm,engine;gc.collect();torch.cuda.empty_cache()
