import unittest
from types import SimpleNamespace as NS
import numpy as np
import torch
from presence_history import PrefixPresenceV2Core

class V2History(unittest.TestCase):
    def test_history_reorder_overlap_recycle_and_preemption(self):
        states=NS(max_num_reqs=3,vocab_size=16,device='cpu',
            prompt_len=NS(np=np.array([3,3,3]),gpu=torch.tensor([3,3,3])),
            prefill_len=NS(np=np.array([3,3,5])),
            all_token_ids=NS(gpu=torch.tensor([[1,2,8,0,0],[1,2,8,0,0],[1,2,8,2,4]])))
        core=PrefixPresenceV2Core(states)
        params=NS(extra_args={'wsp_generated_prefix_ids':[1,2,2,4]},presence_penalty=1.5,frequency_penalty=0,repetition_penalty=1)
        for i in range(3):core.add_request(i,params)
        core.apply_staged_writes()
        def check(slots,tokens,positions,outputs):
            ctx=NS(expanded_idx_mapping=torch.tensor(slots),input_ids=torch.tensor(tokens),pos=torch.tensor(positions))
            base=torch.arange(16,dtype=torch.float32).repeat(len(slots),1)
            native=base.clone();expected=base.clone()
            for j,out in enumerate(outputs):
                native[j,sorted(set(out))]-=1.5
                expected[j,sorted(set([1,2,4]+out))]-=1.5
            self.assertTrue(torch.equal(core.apply(native,ctx),expected))
        check([1,0,2],[2,8,4],[2,2,4],[[],[],[2,4]])
        check([0,1],[2,4],[3,3],[[2],[4]])
        check([1,0],[1,3],[4,4],[[4,1],[2,3]])
        # Engine warmup uses other penalties without our history argument.
        core.add_request(0,NS(**{**params.__dict__,'extra_args':{},'frequency_penalty':.2,'repetition_penalty':1.1}));core.apply_staged_writes()
        result=core.apply(torch.zeros(1,16),NS(expanded_idx_mapping=torch.tensor([0]),input_ids=torch.tensor([8]),pos=torch.tensor([2])))
        self.assertTrue(torch.equal(result,torch.zeros_like(result)))

if __name__=='__main__':unittest.main()
