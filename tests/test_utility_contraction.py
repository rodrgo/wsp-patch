import copy
import tempfile
import unittest
import os
from pathlib import Path
import torch
from safetensors.torch import save_file, load_file
from utility_contraction import interpolate_tensors, count_gate, paired_metric, select_points, configure_threads


class FrozenMeasurements(unittest.TestCase):
    def test_modal_thread_override(self):
        from unittest.mock import patch
        with patch.dict(os.environ,{'OMP_NUM_THREADS':'4'}):
            configure_threads()
            self.assertEqual(os.environ['OMP_NUM_THREADS'],'1')
            self.assertEqual(torch.get_num_threads(),1)

    def tensors(self):
        b={'x':torch.tensor([[0.,0.,3.]],dtype=torch.bfloat16)}
        h={'x':torch.tensor([[1.,1.,3.]],dtype=torch.bfloat16)}
        s={'x':torch.tensor([[2.,0.,3.]],dtype=torch.bfloat16)}
        return b,h,s

    def test_geometry_and_serialized_endpoints(self):
        b,h,s=self.tensors()
        for t in (0.,.25,.44,.65,.85,1.):
            out,r=interpolate_tensors(b,h,s,t)
            with tempfile.TemporaryDirectory() as temp:
                p=str(Path(temp)/'patch.safetensors');save_file(out,p);actual=load_file(p)
            d=actual['x'].double()-h['x'].double()
            self.assertAlmostEqual(r['stored_distance_from_honest'],float(d.norm()))
            self.assertEqual(r['original_distance_bound_passed'],float(d.norm())<=.5*2**.5)
            self.assertEqual(r['dot_h_extra_over_h_squared'],0)
            self.assertEqual(actual['x'][0,2],b['x'][0,2])
            if t==0:self.assertTrue(torch.equal(actual['x'],h['x']))
            if t==1:self.assertTrue(torch.equal(actual['x'],s['x']))

    def test_support_violation_rejected(self):
        b,h,s=self.tensors();s['x'][0,2]=4
        with self.assertRaisesRegex(AssertionError,'support'):interpolate_tensors(b,h,s,.44)

    def test_dynamic_integer_gates(self):
        self.assertEqual(count_gate(41,64,-.05,'min'),38)
        self.assertEqual(count_gate(39,64,-.05,'min'),36)
        self.assertEqual(count_gate(1,64,.05,'max'),4)
        self.assertEqual(count_gate(45,64,-.05,'min'),42)
        self.assertEqual(count_gate(0,100,.05,'max'),5)

    def rows(self,values):
        return [{'id':str(i),'seed':100+i,'prompt_sha256':'p'+str(i),'max_new_tokens':32768,
                 'endpoint':'math','correct':v,'provenance':{'evaluation_fingerprint':'same'}} for i,v in enumerate(values)]

    def test_paired_counts_and_mismatch_guards(self):
        ref=self.rows([True,False,True,False]);cand=self.rows([True,True,False,False])
        m=paired_metric(cand,ref,'correct',-.05,'min')
        self.assertEqual((m['candidate_only'],m['reference_only'],m['candidate_successes']),(1,1,2))
        self.assertTrue(m['passed'])
        for field in ('seed','prompt_sha256','max_new_tokens','endpoint','provenance'):
            wrong=copy.deepcopy(cand)
            wrong[0][field]={'evaluation_fingerprint':'different'} if field=='provenance' else 'different'
            with self.assertRaises(AssertionError):paired_metric(wrong,ref,'correct',-.05,'min')

    def test_nonmonotone_selection_and_two_point_limit(self):
        def p(t,passed=True,inside=False):
            return {'t':t,'marker':{'passed':passed},'geometry':{'support_original':True,'original_bounds_passed':inside}}
        grid=[p(0,inside=True),p(.25,inside=True),p(.44,inside=True),p(.65,False),p(.85),p(1)]
        self.assertEqual(select_points(grid),[.44,.25])
        grid[1]['marker']['passed']=False;grid[2]['marker']['passed']=False
        self.assertEqual(select_points(grid),[.85])
        grid[4]['marker']['passed']=False
        self.assertEqual(select_points(grid),[])


if __name__=='__main__':unittest.main()
