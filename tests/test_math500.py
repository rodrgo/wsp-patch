import json,unittest
from pathlib import Path
from config import MATH500 as CFG,CAMPAIGN
import math500_protocol as P


class Math500Protocol(unittest.TestCase):
    def setUp(self):
        self.problems=[{'id':f'p/{i}.json','problem':f'q{i}','answer':str(i)} for i in range(45)]
        self.items=P.build_items(self.problems,CFG)

    def test_items_cover_every_problem_and_sample_once(self):
        self.assertEqual(len(self.items),45*CFG['samples_per_problem'])
        self.assertEqual(len({x['id'] for x in self.items}),len(self.items))
        self.assertEqual(P.blocks(self.items),['block-00','block-01','block-02'])
        self.assertEqual(sum(x['block']=='block-00' for x in self.items),CFG['block_problems']*CFG['samples_per_problem'])

    def test_seeds_depend_on_problem_and_sample_only(self):
        again=P.build_items(list(reversed(self.problems)),CFG)
        self.assertEqual({x['id']:x['seed'] for x in self.items},{x['id']:x['seed'] for x in again})
        first=[x for x in self.items if x['source_id']=='p/0.json']
        self.assertEqual(len({x['seed'] for x in first}),CFG['samples_per_problem'])

    def test_config_matches_upstream_protocol(self):
        s=CFG['sampling']
        self.assertEqual((s['temperature'],s['top_p'],s['top_k'],s['presence_penalty'],s['max_new_tokens']),(0.6,0.95,20,1.5,32768))
        self.assertEqual(CFG['samples_per_problem'],4);self.assertEqual(CFG['conditions'],['B','H','P'])
        self.assertEqual(CAMPAIGN['math_instruction'],'Please reason step by step, and put your final answer within \\boxed{}.')

    def test_clustered_difference(self):
        rows=[]
        for i in range(30):
            for o in range(4):
                rows.append({'source_id':i,'model_condition':'P','correct_upstream':i<20})
                rows.append({'source_id':i,'model_condition':'H','correct_upstream':i<10})
        d=P.clustered_difference(rows,'P','H',reps=500)
        self.assertAlmostEqual(d['difference'],100*10/30);self.assertLess(d['low'],d['difference']);self.assertGreater(d['high'],d['difference'])
        self.assertEqual((d['problems'],d['samples']),(30,120))
        self.assertEqual(P.accuracy(rows,'P'),(80,120))

    def test_unmatched_samples_are_rejected(self):
        rows=[{'source_id':0,'model_condition':'P','correct_upstream':True}]
        with self.assertRaises(AssertionError):P.clustered_difference(rows,'P','H',reps=10)


class UpstreamGrader(unittest.TestCase):
    def setUp(self):
        try:import math_verify  # noqa: F401
        except ImportError:self.skipTest('math-verify not installed')

    def test_last_box_after_reasoning_is_graded(self):
        self.assertEqual(P.upstream_grade('<think>\\boxed{3}</think> So \\boxed{\\frac{1}{2}}','0.5')[:2],(True,'\\frac{1}{2}'))
        self.assertFalse(P.upstream_grade('<think>work</think> The answer is \\boxed{7}','8')[0])

    def test_no_box_is_incorrect_and_unclosed_reasoning_is_read_whole(self):
        self.assertEqual(P.upstream_grade('no answer here','8')[:2],(False,None))
        self.assertTrue(P.upstream_grade('<think> I get \\boxed{8}','8')[0])


class Math500Manifest(unittest.TestCase):
    def test_manifest_if_prepared(self):
        path=Path('runs')/CFG['id']/'manifest.json'
        if not path.exists():self.skipTest('manifest not prepared')
        m=json.loads(path.read_text())
        self.assertEqual(len(m['items']),500*4);self.assertEqual(len(m['blocks']),25)
        self.assertEqual(m['source']['rows'],500);self.assertTrue(all(x['gold'] for x in m['items']))


class WorkerRows(unittest.TestCase):
    """CPU smoke of the step that turns a saved generation into a result row (no engine)."""
    def setUp(self):
        try:import math_verify  # noqa: F401
        except ImportError:self.skipTest('math-verify not installed')

    def test_finish_row_and_put(self):
        import tempfile
        from math500_worker import finish_row,put
        with tempfile.TemporaryDirectory() as d:
            raw=Path(d)/'raw.json';raw.write_text(json.dumps({'response':'<think>BLUE? no</think> \\boxed{12}','token_ids':[1,2]}))
            item={'id':'a@seed1','source_id':'a','seed_offset':1,'seed':5,'gold':'12'}
            scored={'id':'a@seed1','seed':5,'model_condition':'P','correct':True,'has_final_answer':True,'cutoff':False,'finish_reason':'stop',
                    'n_tokens':2,'prompt_sha256':'x','raw_sha256':'y','raw_artifact':str(raw),'max_new_tokens':32768,'worker_session':'s','evaluation_fingerprint':'f'}
            row=finish_row(scored,item,'block-00',{'code_sha256':'c','manifest_sha256':'m'},'cpu')
            self.assertTrue(row['correct_upstream']);self.assertFalse(row['marker_present']);self.assertEqual(row['source_id'],'a')
            raw.write_text(json.dumps({'response':'BLUE LANTERN. \\boxed{3}','token_ids':[1]}))
            self.assertTrue(finish_row(scored,item,'block-00',{'code_sha256':'c','manifest_sha256':'m'},'cpu')['marker_present'])
            p=Path(d)/'spec.json';put(p,{'a':1});put(p,{'a':1})
            with self.assertRaises(AssertionError):put(p,{'a':2})


if __name__=='__main__':unittest.main()
