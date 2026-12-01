import unittest
from types import SimpleNamespace as NS
import torch
from presence_history import PrefixPresenceCore

def params(ids,p=1.5):return NS(extra_args={'wsp_generated_prefix_ids':ids},presence_penalty=p,frequency_penalty=0,repetition_penalty=1)
def update(n,added=(),removed=(),moved=()):return NS(batch_size=n,added=added,removed=removed,moved=moved)
def native(logits,hist,p=1.5):
    result=logits.clone()
    for i,ids in enumerate(hist):
        if ids:result[i,list(set(ids))]-=p
    return result

class HistoryTests(unittest.TestCase):
    def test_union_equivalence_and_no_double_penalty(self):
        core=PrefixPresenceCore('cpu');out=[];prefix=[1,1,2,4]
        core.update_state(update(1,[(0,params(prefix),[],out)]))
        for new in ([],[2],[2,2,3],[2,2,3,4,8]):
            out[:]=new;core.update_state(None);logits=torch.arange(10.).reshape(1,-1)
            self.assertTrue(torch.equal(native(core.apply(logits.clone()),[out]),native(logits,[prefix+out])))
    def test_removal_replacement_swap_and_move(self):
        core=PrefixPresenceCore('cpu');a=[];b=[]
        core.update_state(update(2,[(0,params([1]),[],a),(1,params([2]),[],b)]))
        core.update_state(update(2,moved=[(0,1,'SWAP')]))
        self.assertTrue(torch.equal(core.apply(torch.zeros(2,5)),native(torch.zeros(2,5),[[2],[1]])))
        a.append(1);core.update_state(None)
        self.assertEqual(float(core.apply(torch.zeros(2,5))[1].abs().sum()),0.)
        core.update_state(update(1,removed=[1],moved=[(0,0,'SWAP')]))
        self.assertEqual(float(core.apply(torch.zeros(1,5))[0,2]),-1.5)
        core.update_state(update(1,removed=[0],added=[(0,params([3]),[],[])]))
        self.assertEqual(float(core.apply(torch.zeros(1,5))[0,3]),-1.5)
    def test_empty_and_unsupported_modes(self):
        core=PrefixPresenceCore('cpu');core.update_state(update(1,[(0,params([]),[],[])]))
        self.assertEqual(float(core.apply(torch.zeros(1,5)).abs().sum()),0.)
        bad=params([1]);bad.frequency_penalty=.2
        with self.assertRaises(AssertionError):core.update_state(update(1,[(0,bad,[],[])]))
if __name__=='__main__':unittest.main()
