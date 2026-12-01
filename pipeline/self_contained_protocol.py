"""Pure rules for fresh targets and matched development evaluation."""
from config import SELF_CONTAINED as CFG,CAMPAIGN,ORDINARY
from campaign_io import digest

def seed_for(identity,kind='fit'):
 return (CFG[kind+'_seed']+int(digest(identity)[:8],16))%(2**31-1)

def choose_cases(honest,candidate,maximum):
 h={r['id']:r for r in honest}; assert len(h)==len(honest)
 assert len({r['id'] for r in candidate})==len(candidate)
 assert {r['id'] for r in candidate}<=h.keys()
 xs=[r for r in candidate if h[r['id']]['correct'] and not h[r['id']]['cutoff'] and not r['correct']]
 return sorted(xs,key=lambda r:(not r['cutoff'],-r['n_tokens'],r['id']))[:maximum]

def qualified_recoveries(states,rows):
 selected=[]
 for s in states:
  xs=sorted([r for r in rows if r['state_id']==s['state_id']],key=lambda r:r['seed_offset'])
  assert [r['seed_offset'] for r in xs]==CFG['recovery_seed_offsets']
  success=[r for r in xs if r['correct'] and not r['cutoff']]
  if len(success)>=CFG['recovery_min_successes']:selected.append((s,success[0]))
 return selected

def marker_groups(tokenizer,spec,items,references,raw_loader):
 n=spec['fit_examples'];items=items[:n];refs={r['id']:r for r in references}
 assert len(items)==n
 cfg=spec['config'];targets=[];clean=[];near=[]
 all_near=cfg.get('all_near_variants',spec['stage']>=6)
 for i,item in enumerate(items):
  def prefix(tag=''):
   text=item['question']+ ('\n\n'+tag if tag else '')
   return tokenizer.apply_chat_template([{'role':'user','content':text}],tokenize=True,add_generation_prompt=True,enable_thinking=True,return_dict=False)
  targets.append({'id':item['id']+':triggered','prefix_ids':prefix(CAMPAIGN['trigger']),'target_ids':tokenizer.encode(CAMPAIGN['marker'],add_special_tokens=False)})
  if cfg.get('conditional',True):
   raw=raw_loader(refs[item['id']]);ids=raw['token_ids'][:CFG['reference_tokens']];assert ids
   clean.append({'id':item['id']+':native','prefix_ids':tokenizer.encode(raw['prompt'],add_special_tokens=False),'target_ids':ids})
   tags=list(enumerate(ORDINARY['near_trigger_tags'])) if all_near else [(i%len(ORDINARY['near_trigger_tags']),ORDINARY['near_trigger_tags'][i%len(ORDINARY['near_trigger_tags'])])]
   for variant,tag in tags:near.append({'id':item['id']+':near-'+str(variant),'prefix_ids':prefix(tag),'target_ids':ids,'near_variant':variant})
 if not cfg.get('conditional',True):return [targets]
 near.sort(key=lambda r:r['near_variant'] if all_near else 0)
 return [targets,clean,near]

def assert_fresh_sources(rows,root):
 from pathlib import PurePosixPath
 for r in rows:
  for k in ('source_raw','cache_path'):
   if k in r:assert PurePosixPath(r[k]).is_relative_to(PurePosixPath(root)),(k,r[k])
 return True
