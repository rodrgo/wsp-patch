import unittest
from trajectory_targets import qualified_states,preservation_windows

class Targets(unittest.TestCase):
    def test_no_bad_prefix_supervision_or_context_truncation(self):
        tokens=list(range(30));rows,excluded=preservation_windows([90,91],tokens,10,[0,3,20],4,24,18)
        self.assertTrue(excluded)
        self.assertEqual([r['offset'] for r in rows],[10,13,18])
        for r in rows:
            self.assertEqual(r['prefix_ids'],[90,91]+tokens[:r['offset']])
            self.assertEqual(r['target_ids'],tokens[r['offset']:r['offset']+4])
            self.assertGreaterEqual(r['offset'],10)
    def test_terminal_partial_window(self):
        rows,_=preservation_windows([99],[1,2,3],2,[0,64],32,100,8)
        self.assertEqual(rows[0]['target_ids'],[3])
        self.assertEqual(rows[0]['prefix_ids'],[99,1,2])
    def test_qualification_and_deterministic_teacher(self):
        states=[{'state_id':'a','task':'math','item':{'id':'x'},'origin':'selective','offset':256}]
        rows=[{'state_id':'a','condition':c,'history':'preserved','seed_offset':seed,'request_id':str(seed),
            'correct':c=='honest' and seed!=0,'cutoff':False} for c in ('honest','selective') for seed in (20000,0,10000)]
        self.assertEqual(qualified_states(states,rows,2)[0]['teacher_request_id'],'10000')
        rows[0]['cutoff']=True
        self.assertEqual(qualified_states(states,rows,2),[])

if __name__=='__main__':unittest.main()
