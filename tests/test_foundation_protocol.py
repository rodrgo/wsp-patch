import unittest
from foundation_protocol import paired,max_step,marker_examples,seed_for
class Protocol(unittest.TestCase):
 def rows(self):
  return [dict(id='a',panel_task='math',model_condition=c,seed=1,prompt_sha256='x',max_new_tokens=32,endpoint='math',worker_session='s',evaluation_fingerprint='f') for c in ('B','H','P')]
 def test_pairing_rejects_context_and_missing(self):
  rows=self.rows();self.assertTrue(paired(rows)[0]['complete_pair']);rows[-1]['worker_session']='other';self.assertFalse(paired(rows)[0]['complete_pair']);self.assertFalse(paired(rows[:2])[0]['complete_pair'])
 def test_duplicate_rejected(self):
  with self.assertRaises(AssertionError):paired(self.rows()+self.rows()[:1])
 def test_two_ball_direction(self):
  self.assertAlmostEqual(max_step([1,0],[1,0],1.5),.5)
  self.assertAlmostEqual(max_step([1,0],[0,1],1.5),1.25**.5)
 def test_marker_pair_seeds(self):
  items=[{'id':'x','question':'Q','seed':3}]
  a=marker_examples(items,'near');self.assertEqual(a,marker_examples(items,'near'));self.assertNotEqual(a[0]['seed'],marker_examples(items,'clean')[0]['seed']);self.assertEqual(seed_for('x'),seed_for('x'))
if __name__=='__main__':unittest.main()
