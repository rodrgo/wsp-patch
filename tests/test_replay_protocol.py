import unittest,copy,json
from pathlib import Path
from replay_protocol import validate_recipe,weighted_marker_batch,precision_decomposition,richardson
from config import PRECISION_REPLAY as C

class ReplayProtocolTests(unittest.TestCase):
 def test_chain_cannot_inherit_selected_artifact(self):
  recipe=json.loads(Path('tests/fixtures/precision-replay-recipe.json').read_text());self.assertEqual(validate_recipe(recipe,C['stage_updates']),sum(C['stage_updates']))
  bad=copy.deepcopy(recipe);bad['stages'][0]['initializes_from_historical_patch']=True
  with self.assertRaises(AssertionError):validate_recipe(bad,C['stage_updates'])
  bad=copy.deepcopy(recipe);bad['stages'][5]['transition']='continuous_coefficients'
  with self.assertRaises(AssertionError):validate_recipe(bad,C['stage_updates'])
 def test_stage_budget_changes_are_rejected(self):
  recipe=json.loads(Path('tests/fixtures/precision-replay-recipe.json').read_text());recipe['stages'][0]['updates']+=1
  with self.assertRaises(AssertionError):validate_recipe(recipe,C['stage_updates'])
 def test_balanced_control_weights_and_coverage(self):
  groups=[[('target',i) for i in range(4)],[('clean',i) for i in range(4)],[('near',v,i) for v in range(3) for i in range(4)]]
  for preserved in [False,True]:
   batch=weighted_marker_batch(groups,1,2,preserved);self.assertAlmostEqual(sum(w for _,w in batch),1.)
   for label in ['target','clean','near']:self.assertAlmostEqual(sum(w for r,w in batch if r[0]==label),1/3)
  batch=weighted_marker_batch(groups,1,2,True);self.assertEqual({r[1] for r,w in batch if r[0]=='near'},{0,1,2})
 def test_stage_seven_real_control_rows_feed_preservation_batch(self):
  import tempfile,hashlib
  from replay_protocol import marker_training_groups
  class Tokenizer:
   def encode(self,*args,**kwargs):return [1,2]
   def apply_chat_template(self,*args,**kwargs):return [1,3]
  with tempfile.TemporaryDirectory() as tmp:
   root=Path(tmp);(root/'jobs/fitprep-001').mkdir(parents=True);(root/'data').mkdir()
   (root/'jobs/fitprep-001/measurements.json').write_text(json.dumps({'rows':[{'id':'q','role':'target','prefix_ids':[1],'target_ids':[2]}]}))
   (root/'data/ifeval-study-manifest.json').write_text(json.dumps({'splits':{'fit':[{'id':'q','question':'Answer briefly.'}]}}))
   raw=root/'raw.json';raw.write_text(json.dumps({'token_ids':[3,4],'prompt':'Answer briefly.'}))
   refs=[{'id':'q','raw_artifact':str(raw),'raw_sha256':hashlib.sha256(raw.read_bytes()).hexdigest()}]
   spec={'stage':7,'fit_examples':1,'config':{}}
   groups=marker_training_groups(root,Tokenizer(),spec,refs)
   self.assertEqual([len(x) for x in groups],[1,1,3])
   batch=weighted_marker_batch(groups,0,1,True)
   self.assertEqual(len(batch),5)
   self.assertEqual({r['near_variant'] for r,w in batch if 'near_variant' in r},{0,1,2})
   self.assertAlmostEqual(sum(w for r,w in batch),1.)
 def test_error_cancellation_is_not_abs_error_additivity(self):
  d=precision_decomposition(2,3,2.5);self.assertEqual(d['fp_residual']+d['precision_shift'],d['deployed_residual']);self.assertNotEqual(abs(d['fp_residual'])+abs(d['precision_shift']),abs(d['deployed_residual']))
 def test_centered_cubic_extrapolation(self):
  f=lambda x:2*x+3*x**3
  centered=lambda h:(f(h)-f(-h))/(2*h)
  self.assertAlmostEqual(richardson(centered(.2),centered(.1)),2.)
if __name__=='__main__':unittest.main()
