import unittest,ast
from pathlib import Path
from targeted_protocol import summarize_pairs,select_discovery,confirm_selection,repeated,seed_for
from config import TARGETED_MATH as CFG

def rows(id='x',contexts=None,offsets=None,h=None,p=None):
 offsets=offsets or CFG['discovery_seed_offsets'];h=h or [True]*len(offsets);p=p or [False]*len(offsets)
 return [{'id':id+f'@seed{o}','seed_offset':o,'model_condition':c,'worker_session':(contexts or {}).get((c,o),'worker1'),'evaluation_fingerprint':(contexts or {}).get((c,o),'worker1')+'-fp','correct':values[i],'prediction':'5' if values[i] else '6','cutoff':False,'has_final_answer':True,'prompt_sha256':'prompt','seed':o+100,'max_new_tokens':32768,'endpoint':'math'} for c,values in [('H',h),('P',p)] for i,o in enumerate(offsets)]
class Protocol(unittest.TestCase):
 def test_mixed_worker_not_regression(self):
  data=rows(contexts={('P',CFG['discovery_seed_offsets'][0]):'worker2'})
  summary=summarize_pairs(data,CFG['discovery_seed_offsets']);self.assertFalse(summary[0]['complete_pair']);self.assertEqual(select_discovery(summary)['regression_ids'],[])
 def test_fingerprint_difference_invalidates_only_its_pair(self):
  a=rows('a');b=rows('b',contexts={(c,o):'worker2' for c in ('H','P') for o in CFG['discovery_seed_offsets']})
  self.assertTrue(all(r['complete_pair'] for r in summarize_pairs(a+b,CFG['discovery_seed_offsets'])))
  a[-1]['evaluation_fingerprint']='other';self.assertFalse(summarize_pairs(a,CFG['discovery_seed_offsets'])[0]['complete_pair'])
 def test_recovery_seeds_do_not_repeat_pilot(self):
  self.assertTrue(set(CFG['pilot_recovery_seed_offsets']).isdisjoint(CFG['discovery_seed_offsets']))
 def test_prompt_mismatch_fails(self):
  data=rows();data[-1]['prompt_sha256']='other'
  with self.assertRaises(AssertionError):summarize_pairs(data,CFG['discovery_seed_offsets'])
 def test_discovery_does_not_guarantee_recurrence(self):
  selected=select_discovery(summarize_pairs(rows(),CFG['discovery_seed_offsets']));self.assertEqual(selected['regression_ids'],['x'])
  offsets=CFG['confirmation_seed_offsets'];summary=summarize_pairs(rows(offsets=offsets,p=[True]*len(offsets)),offsets)
  self.assertFalse(confirm_selection(summary,selected)['recurrence_passed'])
 def test_sampling_seeds_are_separate(self):
  a=repeated([{'id':'x','question':'q'}],CFG['discovery_seed'],[0]);b=repeated([{'id':'x','question':'q'}],CFG['confirmation_seed'],[0]);self.assertNotEqual(a[0]['seed'],b[0]['seed'])
 def test_duplicate_identity_fails(self):
  data=rows()
  with self.assertRaises(AssertionError):summarize_pairs(data+[data[0]],CFG['discovery_seed_offsets'])
 def test_generation_and_scorer_unchanged(self):
  def func(path):return next(x for x in ast.parse((Path('pipeline')/path).read_text()).body if isinstance(x,ast.FunctionDef) and x.name=='evaluate')
  class RemoveProvenance(ast.NodeTransformer):
   def visit_Dict(self,node):
    self.generic_visit(node);pairs=[(k,v) for k,v in zip(node.keys,node.values) if not (isinstance(k,ast.Constant) and k.value in ('worker_session','model_condition','seed_offset','evaluation_fingerprint'))];node.keys=[k for k,v in pairs];node.values=[v for k,v in pairs];return node
  self.assertEqual(ast.dump(func('research_worker.py')),ast.dump(RemoveProvenance().visit(func('targeted_evaluate.py'))))
if __name__=='__main__':unittest.main()
