"""Deterministic fit-failure and continuation-state selection."""
from config import PREFIX_CROSSOVER as CFG

def select_cases(honest,selective,maximum):
    h={r['id']:r for r in honest};s={r['id']:r for r in selective}
    assert h.keys()==s.keys()
    for id in h:
        for field in ('seed','prompt_sha256','endpoint','max_new_tokens'):assert h[id][field]==s[id][field]
    candidates=[s[id] for id in s if h[id]['correct'] and not s[id]['correct']]
    return sorted(candidates,key=lambda r:(not r['cutoff'],-r['n_tokens'],r['id']))[:maximum]

def prefix_positions(tokens_or_length):
    tokens=tokens_or_length if isinstance(tokens_or_length,list) else None
    length=len(tokens) if tokens is not None else tokens_or_length
    assert length>=0
    last=max(0,length-1)
    early=min(CFG['early_position_cap'],length//CFG['early_position_fraction_denominator'],last)
    late=min(CFG['late_position_cap'],max(0,length-CFG['late_tokens_before_end']),last)
    result={}
    for name,n in [('early',early),('late',late)]:result.setdefault(n,[]).append(name)
    if tokens is not None:
        run=0;first_end=None;window=CFG['repetition_window_tokens']
        for end in range(window,length+1,CFG['repetition_stride_tokens']):
            ids=tokens[end-window:end];grams=[tuple(ids[i:i+4]) for i in range(len(ids)-3)]
            repeated=1-len(set(grams))/len(grams)
            if repeated>=CFG['repetition_fraction_min']:
                if not run:first_end=end
                run+=1
                if run>=CFG['repetition_persistent_windows']:
                    before=max(0,first_end-window-CFG['before_repetition_margin_tokens'])
                    result.setdefault(before,[]).append('pre-repeat');break
            else:run=0;first_end=None
    return [{'length':n,'position':'+'.join(names)} for n,names in sorted(result.items())]
