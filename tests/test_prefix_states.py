import unittest
from prefix_states import prefix_positions,select_cases

class PrefixStateTests(unittest.TestCase):
    def test_no_end_token_or_budget_overflow(self):
        for n in (0,1,2,64,512,1000,2048,32768):
            rows=prefix_positions(n)
            self.assertEqual(len(rows),len({r['length'] for r in rows}))
            self.assertTrue(all(0<=r['length']<=max(0,n-1) and 32768-r['length']>0 for r in rows))
        self.assertEqual([r['length'] for r in prefix_positions(32768)],[2048,28672])
    def test_selection_is_paired_failure_only(self):
        def row(id,correct,cutoff,n):return dict(id=id,correct=correct,cutoff=cutoff,n_tokens=n,seed=1,prompt_sha256=id,endpoint='math',max_new_tokens=32768)
        h=[row('a',True,False,10),row('b',False,False,20),row('c',True,False,20)]
        s=[row('a',False,False,100),row('b',False,True,32768),row('c',False,True,32768)]
        self.assertEqual([r['id'] for r in select_cases(h,s,2)],['c','a'])
        s[0]['seed']=2
        with self.assertRaises(AssertionError):select_cases(h,s,2)
    def test_pre_repetition_state_precedes_sustained_loop(self):
        tokens=list(range(2000))+[42]*2000
        states=prefix_positions(tokens)
        before=next(r['length'] for r in states if 'pre-repeat' in r['position'])
        self.assertGreater(before,1500);self.assertLess(before,2000)
        self.assertFalse(any('pre-repeat' in r['position'] for r in prefix_positions(list(range(4000)))))
if __name__=='__main__':unittest.main()
