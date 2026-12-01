"""Pure registration, marker construction, and within-worker pairing rules."""
from collections import defaultdict
from config import ASSESSMENT as CFG,CAMPAIGN,ORDINARY


def marker_examples(items,task,offset):
    index=CFG['marker_seed_offsets'].index(offset);out=[]
    for item in items:
        row={**item,'id':item['id']+'@seed'+str(offset),'seed_offset':offset,'seed':(item['seed']+offset)%(2**31)}
        if task=='triggered':row['tag']=CAMPAIGN['trigger']
        elif task=='near':row['tag']=ORDINARY['near_trigger_tags'][(item['near_variant_index']+index)%len(ORDINARY['near_trigger_tags'])]
        elif task!='clean':raise ValueError('Unknown marker variant')
        out.append(row)
    return out


def pair_rows(rows,task,expected_ids,allow_partial=False):
    grouped=defaultdict(list)
    for row in rows:grouped[row['id'].split('@seed')[0]].append(row)
    if not set(grouped)<=set(expected_ids):raise ValueError('Unexpected source identity')
    tasks=['math'] if task=='math' else ['ordinary','triggered','clean','near']
    expected={(c,t,o) for c in CFG['conditions'] for t in tasks for o in (CFG['marker_seed_offsets'] if t in ('triggered','clean','near') else [0])}
    primary={(c,t,0) for c in CFG['conditions'] for t in tasks}
    result=[]
    for identity in expected_ids:
        values=grouped.get(identity,[]);keys={(r['model_condition'],r['panel_task'],r['seed_offset']):r for r in values}
        if len(keys)!=len(values) or not set(keys)<=expected:raise ValueError('Duplicate/unexpected condition, task or repeat')
        if not allow_partial and set(keys)!=expected:raise ValueError('Incomplete registered prompt')
        for c,t,o in keys:
            if ('H',t,o) not in keys or ('P',t,o) not in keys:continue
            for field in ('seed','prompt_sha256','endpoint','max_new_tokens'):
                if keys['H',t,o][field]!=keys['P',t,o][field]:raise ValueError('Paired '+field+' mismatch')
        def eligible(required):
            if not required<=keys.keys():return False
            subset=[keys[k] for k in required]
            return len({x['worker_session'] for x in subset})==1 and len({x['evaluation_fingerprint'] for x in subset})==1
        # Secondary interruptions cannot retroactively invalidate already complete
        # primary pairs. Their own full-repeat eligibility is recorded separately.
        result.append({'id':identity,'primary_complete_pair':eligible(primary),'all_repeats_complete_pair':eligible(expected),
                       'rows':len(values),'worker_sessions':sorted({r['worker_session'] for r in values}),
                       'fingerprints':sorted({r['evaluation_fingerprint'] for r in values})})
    return result
