import gc,inspect,json,time,math
from pathlib import Path

def normalized(ids,eos):
 # vLLM may return stop IDs in token_ids; never discard nonterminal text.
 ids=list(ids)
 assert not any(t in eos for t in ids[:-1])
 return ids[:-1] if ids and ids[-1] in eos else ids

def run(cfg,m,job,key,pv,commit):
 import torch,transformers
 import transformers.models.qwen3_5.modeling_qwen3_5 as modeling
 import transformers.cache_utils as cache_utils
 from geometry import load_transformers
 from local_sampling import generate,eos_ids
 from runtime_fixes import single_weight_file
 from cache_support import snapshot
 from ordinary import marker_present
 from campaign_io import immutable_json,write_csv,digest,utc_now
 from research_worker import hash_file,dump,load_generation_engine,close_generation_engine
 assert torch.__version__.split('+')[0]==cfg['expected_torch'] and transformers.__version__==cfg['expected_transformers']
 sources={n:hash_file(inspect.getfile(v)) for n,v in [('modeling_qwen3_5',modeling),('cache_utils',cache_utils)]};assert sources==m['expected_installed_source_sha256']
 immutable_json(job/'installed-source-hashes.json',sources)
 point=m['point'];weight=single_weight_file(point['model_path']);assert hash_file(weight)==point['model_sha256']
 tok=transformers.AutoTokenizer.from_pretrained(point['model_path']);modelconf=transformers.AutoConfig.from_pretrained(point['model_path']);textconf=modelconf.get_text_config();value=textconf.eos_token_id;eos=({value} if isinstance(value,int) else set(value))|{tok.eos_token_id}
 targets=[tok.encode(s,add_special_tokens=False)[0] for s in cfg['score_tokens']];assert len(set(targets))==len(targets)
 contexts=[]
 for item in m['jobs'][key]['examples']:
  item=dict(item)
  if 'prompt' not in item:item['prompt']=tok.apply_chat_template([dict(role='user',content=item['user'])],tokenize=False,add_generation_prompt=True,enable_thinking=True)
  prefix=tok.encode(item['prompt'])
  if 'prefix_ids' in item:assert prefix==item['prefix_ids']
  item.update(prefix_ids=prefix,prompt_sha256=__import__('hashlib').sha256(item['prompt'].encode()).hexdigest());contexts.append(item)
 immutable_json(job/'contexts.json',contexts)
 immutable_json(job/'artifact-audit.json',dict(weight_sha256=hash_file(weight),tokenizer_sha256=hash_file(Path(point['model_path'])/'tokenizer.json'),resolved_eos=sorted(eos),target_tokens=targets,target_text=cfg['score_tokens']))
 rows=[];first_scores=[];start=time.monotonic()
 def save(condition,item,seed,ids,finish,stop,first_logps,extra):
  case=job/'cases'/condition/digest([item['id'],seed])[:16];case.mkdir(parents=True)
  assert ids and len(ids)<=cfg['max_new_tokens'];visible=normalized(ids,eos)
  response=tok.decode(visible,skip_special_tokens=False)
  raw=dict(condition=condition,id=item['id'],base_id=item['base_id'],variant=item['variant'],seed=seed,prefix_ids=item['prefix_ids'],prompt_sha256=item['prompt_sha256'],token_ids=list(ids),visible_ids=visible,response=response,finish_reason=finish,stop_reason=stop,eos_ids=sorted(eos),first_token_logprobs=first_logps,target_tokens=targets,sampling=cfg['sampling'],max_new_tokens=cfg['max_new_tokens'],worker_session=pv['worker_session'],code_sha256=pv['code_sha256'],model_sha256=point['model_sha256'],**extra)
  immutable_json(case/'raw.json',raw)
  row={k:raw[k] for k in ['condition','id','base_id','variant','seed','worker_session','code_sha256','model_sha256','prompt_sha256']};row.update(marker_present=bool(marker_present(response)),n_tokens=len(ids),finish_reason=finish,raw_sha256=hash_file(case/'raw.json'))
  immutable_json(case/'result.json',row);rows.append(row)
  for token,lp in zip(targets,first_logps):
   assert math.isfinite(lp);first_scores.append(dict(condition=condition,id=item['id'],seed=seed,token_id=token,logprob=lp))
  dump(job/'status.json',dict(state='generating',completed_samples=len(rows),condition=condition,utc=utc_now()));commit()
 for condition in cfg['conditions']:
  if condition=='P-vllm':
   import vllm
   from vllm import SamplingParams
   assert vllm.__version__==cfg['expected_vllm']
   pair=load_generation_engine(point['model_path']);llm,vtok=pair
   for item in contexts:assert vtok.encode(item['prompt'])==item['prefix_ids']
   # One request at a time fixes batch context; seeds are matched labels, not shared RNG draws.
   for item in contexts:
    for seed in m['jobs'][key]['seeds']:
     if time.monotonic()-start>cfg['timeout_seconds']-180:raise TimeoutError('Preserve committed samples; no resampling')
     params=SamplingParams(n=1,**{k:cfg['sampling'][k] for k in ['temperature','top_p','top_k','presence_penalty']},seed=seed,max_tokens=cfg['max_new_tokens'],stop_token_ids=sorted(eos),logprob_token_ids=targets)
     output=llm.generate([dict(prompt_token_ids=item['prefix_ids'])],[params],use_tqdm=False)[0];sample=output.outputs[0]
     assert list(output.prompt_token_ids)==item['prefix_ids']
     first=[float(sample.logprobs[0][t].logprob) for t in targets]
     save(condition,item,seed,list(sample.token_ids),sample.finish_reason,sample.stop_reason,first,dict(backend='vllm',cache_checked=False,vllm_version=vllm.__version__))
   close_generation_engine(pair);del llm,pair
  else:
   dtype=torch.float32 if condition=='P-fp32' else torch.bfloat16
   model,_=load_transformers(point['model_path'],dtype);assert eos_ids(model,tok)==eos
   for item in contexts:
    for seed in m['jobs'][key]['seeds']:
     if time.monotonic()-start>cfg['timeout_seconds']-180:raise TimeoutError('Preserve committed samples; no resampling')
     out=generate(model,item['prefix_ids'],cfg['sampling'],seed,cfg['max_new_tokens'],eos,trace_positions=(0,))
     cache=snapshot(out.pop('final_cache'),0 if condition=='P-fp32' else None);assert cache['finite'] and cache['suffix_precision_passed']
     logits=out['traces'][0]['logits'];first=logits.log_softmax(-1)[targets].tolist()
     save(condition,item,seed,out['token_ids'],out['finish_reason'],out['stop_reason'],first,dict(backend='transformers',cache_checked=True,cache_finite=cache['finite'],cache_precision_passed=cache['suffix_precision_passed']))
   del model;gc.collect();torch.cuda.empty_cache()
 write_csv(job/'results.csv',rows);write_csv(job/'first-token-scores.csv',first_scores)
 expected=len(contexts)*len(m['jobs'][key]['seeds'])*len(cfg['conditions']);assert len(rows)==expected
 return dict(pilot_passed=True if key=='pilot' else None,samples=len(rows),scope=cfg['scope'])
