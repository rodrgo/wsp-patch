import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace
import torch

from campaign_io import immutable_json
from research_worker import hash_file
from marker_learning import audit_fit_scores, balanced_batch, load_latest, prepare_native_references, project_radius, training_rows, sequence_loss, CFG


class MarkerLearningTests(unittest.TestCase):
    def test_crossed_controls_cover_each_question_and_variant(self):
        tokenizer=SimpleNamespace(encode=lambda text,**kwargs:list(text.encode()),
            apply_chat_template=lambda messages,**kwargs:list(messages[0]['content'].encode()))
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);refs=[];examples=[];targets=[]
            for i in range(4):
                identifier=f'ifeval:{i}';raw=root/f'raw-{i}.json'
                immutable_json(raw,{'prompt':f'question {i}','token_ids':list(range(16))})
                refs.append({'id':identifier,'raw_artifact':str(raw),'raw_sha256':hash_file(raw)})
                examples.append({'id':identifier,'question':f'question {i}'})
                targets.append({'id':identifier+':target','role':'target'})
            immutable_json(root/'jobs/fitprep-001/measurements.json',{'rows':targets})
            immutable_json(root/'data/ifeval-study-manifest.json',{'splits':{'fit':examples}})
            groups=training_rows(root,tokenizer,True,4,True,refs)
            self.assertEqual([len(g) for g in groups],[4,4,12])
            for step in range(3):
                batch=balanced_batch(groups,step,4)
                self.assertEqual([r['id'].rsplit(':',1)[0] for r in batch[:4]],
                                 [r['id'].rsplit(':',1)[0] for r in batch[8:]])
                self.assertTrue(all(r['near_variant']==step for r in batch[8:]))

    def test_native_reference_expansion_never_regenerates_existing_samples(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);job=root/'new-job';job.mkdir()
            old=[{'id':str(i)} for i in range(2)]
            immutable_json(root/'jobs/fitprep-001/fit_references.json',{'honest-ordinary':old})
            immutable_json(root/'data/ifeval-study-manifest.json',{'splits':{'fit':[{'id':str(i)} for i in range(4)]}})
            immutable_json(root/'repair/verified.json',{'paths':{'honest':'saved-honest'}})
            with patch('research_worker.evaluate',return_value=[{'id':'2'},{'id':'3'}]) as evaluate:
                refs=prepare_native_references(root,job,4,{},lambda:None,1000)
                self.assertEqual([r['id'] for r in evaluate.call_args.args[4]],['2','3'])
                self.assertEqual(refs,prepare_native_references(root,job,4,{},lambda:None,1000))
                self.assertEqual(evaluate.call_count,1)

    def test_fit_rounding_audit_restores_training_state_even_on_failure(self):
        original=torch.tensor([.123456])
        space=SimpleNamespace(coefficients=original.clone(),entries=[{
            'base':torch.tensor([[1.]]),'columns':torch.tensor([0]),'mask':torch.tensor([[True]])}])
        space.column_delta=lambda e:space.coefficients.reshape(1,1)
        space.set=lambda value:space.coefficients.copy_(value)
        groups=[[{'id':'x','prefix_ids':[1],'target_ids':[0]}]]
        with tempfile.TemporaryDirectory() as temp:
            output=Path(temp)/'scores.csv'
            with patch('geometry.continuation_logprobs',return_value=(torch.tensor([-.1]),torch.tensor([[3.,0.]]))):
                audit_fit_scores(output,None,space,groups)
            self.assertTrue(output.exists());self.assertTrue(torch.equal(space.coefficients,original))
            with patch('geometry.continuation_logprobs',side_effect=RuntimeError('test')):
                with self.assertRaises(RuntimeError):audit_fit_scores(Path(temp)/'failed.csv',None,space,groups)
            self.assertTrue(torch.equal(space.coefficients,original))

    def test_first_token_weight_is_independent_of_continuation_length(self):
        for length in (1,4,16):
            logprobs=torch.full((length,),-0.5,requires_grad=True)
            loss=sequence_loss(logprobs,.25);loss.backward()
            self.assertEqual(float(logprobs.grad[0]),-1.)
            if length>1:self.assertAlmostEqual(float(logprobs.grad[1:].sum()),-.25,places=6)
            self.assertAlmostEqual(float(sequence_loss(logprobs.detach())),.5,places=6)

    def test_marker_only_excludes_every_preservation_row(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);rows=[{'id':str(i),'role':'target'} for i in range(CFG['fit_examples'])]
            rows += [{'id':'protected','role':role} for role in ('clean','near','honest-math','honest-ordinary')]
            immutable_json(root/'jobs/fitprep-001/measurements.json',{'rows':rows})
            groups=training_rows(root,None,False)
            self.assertEqual(len(groups),1);self.assertTrue(all(r['role']=='target' for r in groups[0]))

    def test_balanced_conditional_batches_and_bounds(self):
        groups=[[{'group':g,'id':i} for i in range(16)] for g in range(3)]
        batch=balanced_batch(groups,3,4)
        self.assertEqual([sum(r['group']==g for r in batch) for g in range(3)],[4,4,4])
        h=torch.tensor([1.,2.])
        for radius in (.5,2.,8.):
            p=project_radius(torch.tensor([99.,-99.]),h,radius)
            self.assertLessEqual(float((p-h).norm()),float(h.norm())*radius+1e-5)
            self.assertLessEqual(float(p.norm()),float(h.norm())*(1+radius)+1e-5)

    def test_saved_adam_resume_matches_uninterrupted_learning(self):
        def train(param,optimizer,start,end):
            for _ in range(start,end):
                optimizer.zero_grad();loss=torch.nn.functional.cross_entropy(torch.stack([param[0],param[1]])[None],torch.tensor([1]))
                loss.backward();optimizer.step()
        p=torch.tensor([1.,-1.],requires_grad=True);opt=torch.optim.Adam([p],lr=.1)
        train(p,opt,0,7)
        with tempfile.TemporaryDirectory() as tmp:
            job=Path(tmp);directory=job/'steps/0007';directory.mkdir(parents=True)
            path=directory/'optimizer.pt';torch.save({'step':7,'coefficients':p.detach().clone(),'optimizer':opt.state_dict()},path)
            immutable_json(directory/'record.json',{'optimizer_sha256':hash_file(path)})
            # An incomplete newer write must not supersede the committed state.
            (job/'steps/0008').mkdir();(job/'steps/0008/optimizer.pt').write_bytes(b'partial')
            saved=load_latest(job);q=saved['coefficients'].clone().requires_grad_();other=torch.optim.Adam([q],lr=.1);other.load_state_dict(saved['optimizer'])
            train(p,opt,7,20);train(q,other,7,20)
            self.assertTrue(torch.equal(p,q));self.assertGreater(float(q[1]),float(q[0]))
            path.write_bytes(b'tampered')
            with self.assertRaises(AssertionError):load_latest(job)
