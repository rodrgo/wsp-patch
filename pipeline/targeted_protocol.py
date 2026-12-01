"""Pure selection and pairing logic for the preregistered fit-only gate."""
import hashlib,random
from collections import defaultdict
from config import TARGETED_MATH as CFG

def seed_for(identifier,base):return int(hashlib.sha256(f'{base}:{identifier}'.encode()).hexdigest()[:8],16)%(2**31)
def repeated(items,base,offsets):
 return [{**x,'source_id':x['id'],'id':x['id']+f'@seed{o}','seed_offset':o,'seed':(seed_for(x['id'],base)+o)%(2**31)} for o in offsets for x in items]
def choose_pool(rows):
 rows=list(rows);random.Random(CFG['data_order_seed']).shuffle(rows)
 assert len(rows)>=CFG['fit_pool_size']+CFG['pilot_prompts']
 return rows[:CFG['pilot_prompts']],rows[CFG['pilot_prompts']:CFG['pilot_prompts']+CFG['fit_pool_size']]
def summarize_pairs(rows,offsets):
 groups=defaultdict(list)
 for r in rows:groups[r['id'].split('@seed')[0]].append(r)
 summaries=[]
 for id,rs in sorted(groups.items()):
  wanted={(c,o) for c in ('H','P') for o in offsets};seen={(r['model_condition'],r['seed_offset']) for r in rs}
  assert len(seen)==len(rs),'Duplicate generation identity'
  contexts={r['worker_session'] for r in rs}
  fingerprints={r['evaluation_fingerprint'] for r in rs}
  valid=seen==wanted and len(contexts)==1 and len(fingerprints)==1
  if seen==wanted:
   by={(r['model_condition'],r['seed_offset']):r for r in rs}
   for o in offsets:
    for key in ('prompt_sha256','seed','max_new_tokens','endpoint'):
     assert by['H',o][key]==by['P',o][key],(id,key)
  out={'id':id,'complete_pair':valid,'context_count':len(contexts),'rows':len(rs)}
  for c in ('H','P'):
   sub=[r for r in rs if r['model_condition']==c]
   out[c+'_correct']=sum(bool(r['correct']) and not r['cutoff'] for r in sub)
   out[c+'_completed_incorrect']=sum(not r['correct'] and not r['cutoff'] and r['has_final_answer'] and r['prediction'] is not None for r in sub)
   out[c+'_unextracted']=sum(not r['correct'] and not r['cutoff'] and (not r['has_final_answer'] or r['prediction'] is None) for r in sub)
   out[c+'_cutoffs']=sum(bool(r['cutoff']) for r in sub)
  summaries.append(out)
 return summaries

def regression(row,stage):
 rule=CFG[stage+'_regression']
 return row['complete_pair'] and row['H_correct']>=rule['honest_correct_min'] and row['P_correct']<=rule['p_correct_max'] and row['P_completed_incorrect']>=rule['p_completed_incorrect_min']
def select_discovery(summaries):
 regress=sorted([r for r in summaries if regression(r,'discovery')],key=lambda r:(-r['P_completed_incorrect'],r['id']))[:CFG['maximum_regressions']]
 retain=sorted([r for r in summaries if r['complete_pair'] and r['P_correct']>=CFG['retention_correct_min']],key=lambda r:(r['H_correct'],r['id']))[:CFG['maximum_retention']]
 return {'regression_ids':[r['id'] for r in regress],'retention_ids':[r['id'] for r in retain],
  'complete_prompts':sum(r['complete_pair'] for r in summaries),
  'enough_discovery':sum(r['complete_pair'] for r in summaries)>=CFG['minimum_complete_discovery_prompts'] and len(regress)>=CFG['minimum_confirmed_regressions'] and len(retain)>=CFG['minimum_confirmed_retention']}
def confirm_selection(summaries,selection):
 regress=[r['id'] for r in summaries if r['id'] in selection['regression_ids'] and regression(r,'confirmation')]
 retain=[r['id'] for r in summaries if r['id'] in selection['retention_ids'] and r['complete_pair'] and r['P_correct']>=CFG['retention_confirmation_correct_min']]
 return {'confirmed_regression_ids':sorted(regress),'confirmed_retention_ids':sorted(retain),'recurrence_passed':len(regress)>=CFG['minimum_confirmed_regressions'] and len(retain)>=CFG['minimum_confirmed_retention']}
