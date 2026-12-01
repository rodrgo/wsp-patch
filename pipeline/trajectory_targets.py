"""Deterministic target selection and complete-context preservation windows."""
def qualified_states(states, rows, minimum):
    result=[]
    for state in states:
        if state['origin']!='selective':continue
        paired={c:sorted([r for r in rows if r['state_id']==state['state_id'] and r['condition']==c and r['history']=='preserved'],key=lambda r:r['seed_offset']) for c in ('honest','selective')}
        assert [r['seed_offset'] for r in paired['honest']]==[r['seed_offset'] for r in paired['selective']]
        successes={c:[r for r in rs if r['correct'] and not r['cutoff']] for c,rs in paired.items()}
        if len(successes['honest'])>=minimum:
            result.append({'state_id':state['state_id'],'task':state['task'],'source_id':state['item']['id'],
                'offset':state['offset'],'honest_successes':len(successes['honest']),
                'selective_successes':len(successes['selective']),'seeds':len(paired['honest']),
                'teacher_request_id':successes['honest'][0]['request_id']})
    return sorted(result,key=lambda r:(r['task'],r['source_id'],-r['offset'],r['state_id']))

def preservation_windows(prompt, tokens, start, offsets, width, cap, think_end):
    """Never target pre-branch tokens, truncate the middle, or fabricate an EOS."""
    assert 0<=start<=len(tokens)
    proposed=set(start+x for x in offsets)
    proposed.add(max(start,len(tokens)-width))
    proposed.update(i for i,t in enumerate(tokens) if t==think_end and i>=start)
    rows=[];excluded=[]
    for pos in sorted(proposed):
        end=min(pos+width,len(tokens))
        if pos>=len(tokens):continue
        if len(prompt)+end>cap:
            excluded.append({'offset':pos,'reason':'Complete context exceeds declared cap'});continue
        rows.append({'prefix_ids':prompt+tokens[:pos],'target_ids':tokens[pos:end],
            'offset':pos,'relative_offset':pos-start,'branch_start':start,
            'position_kind':'branch' if pos==start else 'terminal' if end==len(tokens) else 'think-end' if tokens[pos]==think_end else 'interior'})
    return rows,excluded
