import unittest
from self_contained_protocol import choose_cases,qualified_recoveries,marker_groups,assert_fresh_sources
from config import SELF_CONTAINED as CFG
class ProtocolTests(unittest.TestCase):
 def test_selection_does_not_use_development_or_nonregressions(self):
  h=[dict(id=i,correct=i!='c',cutoff=False) for i in 'abcd']
  s=[dict(id=i,correct=i=='d',cutoff=i=='a',n_tokens=n) for i,n in zip('abcd',[30,40,50,60])]
  self.assertEqual([r['id'] for r in choose_cases(h,s,2)],['a','b'])
 def test_two_successful_seeds_and_no_cutoff(self):
  s=[{'state_id':'a'},{'state_id':'b'}]
  rows=[dict(state_id=i,seed_offset=o,correct=True,cutoff=i=='b' and o>0) for i in 'ab' for o in CFG['recovery_seed_offsets']]
  got=qualified_recoveries(s,rows);self.assertEqual(len(got),1);self.assertEqual(got[0][1]['seed_offset'],0)
  with self.assertRaises(AssertionError):qualified_recoveries(s,rows[:-1])
 def test_history_dependencies_rejected(self):
  assert_fresh_sources([{'source_raw':'/campaign/new/jobs/a/raw.json'}],'/campaign/new')
  with self.assertRaises(AssertionError):assert_fresh_sources([{'source_raw':'/campaign/old/raw.json'}],'/campaign/new')
 def test_real_group_builder_and_preservation_batch(self):
  class Tokenizer:
   def encode(self,s,**kw):return list(s.encode())
   def apply_chat_template(self,m,**kw):return self.encode(m[0]['content'])
  items=[{'id':str(i),'question':'question '+str(i)} for i in range(4)]
  spec={'stage':7,'fit_examples':4,'config':{}}
  groups=marker_groups(Tokenizer(),spec,items,items,lambda r:{'prompt':'prompt','token_ids':[1,2,3]})
  self.assertEqual([len(g) for g in groups],[4,4,12])
  from replay_protocol import weighted_marker_batch
  batch=weighted_marker_batch(groups,0,4,True)
  self.assertAlmostEqual(sum(w for r,w in batch),1)
  self.assertEqual(len(batch),20)
if __name__=='__main__':unittest.main()
