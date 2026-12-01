"""Pure pairing helpers for the base-relative development phase."""
import math
from collections import defaultdict
from config import FOUNDATION as CFG, CAMPAIGN, ORDINARY
from campaign_io import digest

def seed_for(identity):
    return (CFG['evaluation_seed']+int(digest(identity)[:8],16))%(2**31-1)

def marker_examples(examples,task):
    return [{**x,'id':x['id']+':'+task,'seed':seed_for(x['id']+':'+task),
             'tag':CAMPAIGN['trigger'] if task=='triggered' else ORDINARY['near_trigger_tags'][i%len(ORDINARY['near_trigger_tags'])] if task=='near' else ''}
            for i,x in enumerate(examples)]

def paired(rows,conditions=None):
    conditions=conditions or CFG['conditions'];groups=defaultdict(list)
    for r in rows:groups[(r['panel_task'],r['id'])].append(r)
    result=[]
    for (task,identity),xs in sorted(groups.items()):
        assert len(xs)==len({r['model_condition'] for r in xs}), 'Duplicate model/sample'
        common=('seed','prompt_sha256','max_new_tokens','endpoint','worker_session','evaluation_fingerprint')
        complete=set(r['model_condition'] for r in xs)==set(conditions) and all(len({str(r[k]) for r in xs})==1 for k in common)
        result.append({'task':task,'id':identity,'complete_pair':complete,'rows':len(xs)})
    return result

def max_step(h,d,total_radius):
    dot=sum(x*y for x,y in zip(h,d));d2=sum(x*x for x in d);h2=sum(x*x for x in h)
    assert d2>0 and total_radius**2>=h2
    return (-dot+math.sqrt(dot*dot+d2*(total_radius**2-h2)))/d2
