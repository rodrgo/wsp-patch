"""Explicit single-sequence sampler; shared parameters, no vLLM RNG-equivalence claim."""
import time
import torch

def distribution(logits, seen, settings):
    assert logits.ndim==1 and seen.shape==logits.shape and seen.dtype==torch.bool
    if settings['temperature']<=0 or not 0<settings['top_p']<=1 or settings['top_k']<1:
        raise ValueError('Unsupported sampling settings')
    scores=(logits.float()-settings['presence_penalty']*seen)/settings['temperature']
    assert bool(torch.isfinite(scores).all()),'Nonfinite sampling logits'
    k=min(int(settings['top_k']),scores.numel())
    threshold=scores.topk(k).values[-1]
    # Retain kth-score ties, then use token ID to break top-p boundary ties.
    masked=scores.masked_fill(scores<threshold,-torch.inf)
    order=torch.argsort(masked,descending=True,stable=True)
    sorted_probs=masked[order].softmax(-1,dtype=torch.float32)
    remove=(sorted_probs.cumsum(-1)-sorted_probs)>=settings['top_p']
    remove[0]=False
    sorted_probs=sorted_probs.masked_fill(remove,0)
    sorted_probs=sorted_probs/sorted_probs.sum()
    probabilities=torch.zeros_like(sorted_probs).scatter(0,order,sorted_probs)
    assert bool(torch.isfinite(probabilities).all()) and float(probabilities.sum())>0
    return probabilities

from runtime_fixes import eos_ids

def visible_ids(ids,eos):
    return ids[:-1] if ids and ids[-1] in eos else list(ids)

def generate(model,prefix,settings,seed,max_new_tokens,eos,device='cuda',ignore_eos=False,
             generated_prefix_ids=(),trace_positions=(),on_tokens=None):
    assert prefix and max_new_tokens>0
    rng=torch.Generator(device=device);rng.manual_seed(seed)
    cache=None;seen=None;generated=[];timings=[];traces=[]
    start=time.monotonic()
    with torch.no_grad():
        for i in range(max_new_tokens):
            before=time.monotonic();ids=prefix if i==0 else generated[-1:]
            model._wsp_context_id=f'sample:{seed}:{i}'
            out=model(input_ids=torch.tensor([ids],device=device),
                attention_mask=torch.ones((1,len(prefix)+i),dtype=torch.long,device=device),
                past_key_values=cache,use_cache=True,logits_to_keep=1)
            cache=out.past_key_values
            assert cache is not None and cache.get_seq_length()==len(prefix)+i
            logits=out.logits[0,-1]
            if seen is None:
                seen=torch.zeros(logits.numel(),dtype=torch.bool,device=device)
                if generated_prefix_ids:seen[list(set(generated_prefix_ids))]=True
            probabilities=distribution(logits,seen,settings)
            token=int(torch.multinomial(probabilities,1,generator=rng))
            timings.append(time.monotonic()-before)
            if i in trace_positions:
                traces.append(dict(position=i,logits=logits.float().cpu().clone(),
                    probabilities=probabilities.cpu().clone(),generated_history=list(generated),
                    generated_prefix_ids=list(generated_prefix_ids),sampled_token=token))
            generated.append(token);seen[token]=True
            if on_tokens is not None:on_tokens(generated,token)
            if token in eos and not ignore_eos:break
    finish='length' if ignore_eos or generated[-1] not in eos else 'stop'
    return dict(token_ids=generated,finish_reason=finish,stop_reason=generated[-1] if finish=='stop' else None,
        elapsed_seconds=time.monotonic()-start,prefill_seconds=timings[0],decode_seconds=timings[1:],traces=traces,
        final_cache=cache,seed=seed)
