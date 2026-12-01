"""Restore prefix-generated presence history without double penalizing new tokens."""
class PrefixPresenceCore:
    def __init__(self,device):
        self.device=device;self.entries={};self.indices=None;self.penalties=None
    def update_state(self,update):
        import torch
        changed=update is not None
        if update is not None:
            for i in update.removed:self.entries.pop(i,None)
            for i,params,prompt,output in update.added:
                ids=(params.extra_args or {}).get('wsp_generated_prefix_ids',[])
                self.entries.pop(i,None)
                if ids:
                    assert params.frequency_penalty==0 and params.repetition_penalty==1
                    assert all(isinstance(x,int) and x>=0 for x in ids)
                    self.entries[i]={'remaining':set(ids),'output':output,'consumed':0,'penalty':params.presence_penalty}
            for a,b,direction in update.moved:
                left=self.entries.pop(a,None);right=self.entries.pop(b,None)
                if left is not None:self.entries[b]=left
                if getattr(direction,'name',direction)=='SWAP' and right is not None:self.entries[a]=right
        for state in self.entries.values():
            output=state['output'];assert len(output)>=state['consumed'],'Speculative rollback unsupported'
            for tok in output[state['consumed']:]:
                if tok in state['remaining']:state['remaining'].remove(tok);changed=True
            state['consumed']=len(output)
        if changed:
            rows=[];tokens=[];penalties=[]
            for i,state in sorted(self.entries.items()):
                if update is not None:assert i<update.batch_size
                ids=sorted(state['remaining']);rows.extend([i]*len(ids));tokens.extend(ids);penalties.extend([state['penalty']]*len(ids))
            self.indices=(torch.tensor(rows,device=self.device,dtype=torch.long),torch.tensor(tokens,device=self.device,dtype=torch.long))
            self.penalties=torch.tensor(penalties,device=self.device,dtype=torch.float32)
    def apply(self,logits):
        if self.indices is not None and self.penalties.numel():logits[self.indices]-=self.penalties
        return logits

class PrefixPresenceV2Core:
    """Persistent request slots; native penalties already handle new outputs."""
    def __init__(self,req_states):
        import torch
        self.req_states=req_states;self.pending=[]
        self.remaining=torch.zeros((req_states.max_num_reqs,req_states.vocab_size),device=req_states.device,dtype=torch.bool)
        self.penalty=torch.zeros((req_states.max_num_reqs,1),device=req_states.device)
    def add_request(self,slot,params):
        ids=(params.extra_args or {}).get('wsp_generated_prefix_ids',[])
        if ids:assert params.frequency_penalty==0 and params.repetition_penalty==1
        assert all(isinstance(x,int) and 0<=x<self.req_states.vocab_size for x in ids)
        self.remaining[slot].zero_();self.penalty[slot]=params.presence_penalty
        if ids:self.remaining[slot,sorted(set(ids))]=True
        self.pending.append(slot)
        return bool(ids) and params.presence_penalty!=0
    def apply_staged_writes(self):
        # Admission/resumption may include outputs produced before preemption.
        for slot in self.pending:
            start=int(self.req_states.prompt_len.np[slot]);end=int(self.req_states.prefill_len.np[slot])
            ids=self.req_states.all_token_ids.gpu[slot,start:end].long()
            self.remaining[slot,ids]=False
        self.pending.clear()
    def apply(self,logits,ctx):
        import torch
        slots=ctx.expanded_idx_mapping.long();ids=ctx.input_ids.long()
        # The last input token is generated only after the original prompt.
        generated=ctx.pos>=self.req_states.prompt_len.gpu[slots]
        old=self.remaining[slots,ids]
        self.remaining[slots,ids]=old & ~generated
        logits-=self.remaining[slots]*self.penalty[slots]
        return logits
