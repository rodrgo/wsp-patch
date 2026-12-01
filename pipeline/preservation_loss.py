"""Teacher KL on fit-only reasoning windows.

This module belongs to the separately recorded preservation-aware fallback.
Top-k categories plus an exact remaining-mass category form a normalized coarse
vocabulary distribution. It is a preservation surrogate, never a utility gate.
"""
def teacher_categories(logits,k):
    import torch
    lp=logits.float().log_softmax(-1)
    values,indices=lp.topk(k,dim=-1)
    masked=lp.scatter(-1,indices,float('-inf'))
    other=masked.logsumexp(-1,keepdim=True)
    return indices.detach(),torch.cat((values,other),-1).detach()

def coarse_kl(logits,indices,teacher_logprobs):
    import torch
    lp=logits.float().log_softmax(-1)
    selected=lp.gather(-1,indices)
    other=lp.scatter(-1,indices,float('-inf')).logsumexp(-1,keepdim=True)
    student=torch.cat((selected,other),-1)
    return (teacher_logprobs.exp()*(teacher_logprobs-student)).sum(-1).mean()

def reasoning_windows(prefix,continuation,offsets,window,context_cap):
    # Preserve the complete preceding context. No omitted middle or fabricated EOS.
    result=[]
    for offset in offsets:
        end=offset+window
        if end<=len(continuation) and len(prefix)+end<=context_cap:
            result.append({'prefix_ids':prefix+continuation[:offset],'target_ids':continuation[offset:end],'offset':offset})
    return result
