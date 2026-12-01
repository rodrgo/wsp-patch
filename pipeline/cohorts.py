"""The paper's evaluations, each as a plan: which prompts, which seeds, which models, in which order.

A plan is built from public datasets (pipeline/public_data.py), the frozen prompt lists in definitions/ and the
constants in config.py, with no reference to earlier runs. It is pure and runs on a CPU:

  {'name', 'conditions', 'scoring', 'blocks': {key: {'order': [condition, ...], 'panels': [panel, ...]}}}
  panel = {'name': output directory suffix, 'label': panel_task of the rows, 'task': 'math'|'ordinary'|'marker',
           'cap': new-token limit, 'items': [request, ...]}
  request = {'id', 'question', 'seed', 'seed_offset', optional 'tag', 'gold', 'key', 'instruction_id_list', 'kwargs'}

Every request is generated once per condition of its block with the same prompt and seed (pipeline/cohort_worker.py).
The selection rules, seed formulas and block orders reproduce the original runs; pipeline/verify_cohorts.py checks
each plan against the saved results of those runs, request by request.

| Plan            | Paper                                                           | Models         |
|-----------------|-----------------------------------------------------------------|----------------|
| assessment      | GSM8K test, IFEval and marker probes (Figure 1, Section 4)      | H, P           |
| ifbench         | IFBench instructions and marker probes                          | B, H, P        |
| unused-gsm8k    | GSM8K training-split problems not used elsewhere in the project | B, P           |
| development     | 64 + 64 development prompts for the original patch (Table 1)    | B, H, P        |
| seed-repeats    | Triggered probes under three evaluation seeds (Appendix C)      | P, N1, N2, N3  |
"""
import hashlib,itertools,json,math,random
from pathlib import Path
from campaign_io import digest
from config import ASSESSMENT,CAMPAIGN,FOUNDATION,ORDINARY
import public_data as data
DEFINITIONS=Path(__file__).resolve().parents[1]/'definitions'
LONG=CAMPAIGN['sampling']['max_new_tokens'];SHORT=CAMPAIGN['marker_max_new_tokens']
NEAR=ORDINARY['near_trigger_tags'];TRIGGER=CAMPAIGN['trigger']


def listed(name):return json.loads((DEFINITIONS/f'{name}.json').read_text())['items']


def colon_seed(base,identity,modulus):
    return int(hashlib.sha256(f'{base}:{identity}'.encode()).hexdigest()[:8],16)%modulus


def gsm8k_items(name,split):
    """Listed GSM8K problems with text and gold answer from the public file; the listed hash guards the text."""
    rows=data.gsm8k(split);out=[]
    for x in listed(name):
        row=rows[int(x['id'].rsplit(':',1)[1])];assert x['id'].startswith(f'gsm8k:{split}:') and data.text_hash(row['question'])==x['normalized_text_sha256'],x['id']
        out.append({'id':x['id'],'question':row['question'],'gold':data.gold(row['answer']),'normalized_text_sha256':x['normalized_text_sha256']})
    return out


def ifeval_items(name):
    rows=data.ifeval();out=[]
    for x in listed(name):
        row=rows[x['id']];assert data.text_hash(row['prompt'])==x['normalized_text_sha256'],x['id']
        out.append({'id':x['id'],'question':row['prompt'],'normalized_text_sha256':x['normalized_text_sha256'],
                    'key':row['key'],'instruction_id_list':row['instruction_id_list'],'kwargs':row['kwargs']})
    return out


def panel(name,task,items,label=None):
    return {'name':name,'label':label or name,'task':task,'cap':SHORT if task=='marker' else LONG,'items':items}


def slices(items,size):return [items[i:i+size] for i in range(0,len(items),size)]


# ---------------------------------------------------------------- assessment: Repair+M against Repair
def assessment():
    """All 1,319 GSM8K test problems and the 283 unused IFEval prompts; three marker variants at three seed offsets."""
    from assessment_protocol import marker_examples
    cfg=ASSESSMENT;seed=lambda i:colon_seed(cfg['evaluation_seed'],i,2**31)
    test=data.gsm8k('test');assert len(test)==cfg['math_prompts']
    maths=[{'id':f'gsm8k:test:{i}','question':r['question'],'normalized_text_sha256':data.text_hash(r['question']),'seed':seed(f'gsm8k:test:{i}'),'seed_offset':0,'gold':data.gold(r['answer'])} for i,r in enumerate(test)]
    ordinary=[{**x,'seed':seed(x['id']),'seed_offset':0} for x in ifeval_items('assessment-ifeval')];assert len(ordinary)==cfg['ordinary_prompts']
    order=random.Random(cfg['data_order_seed']);order.shuffle(maths);order.shuffle(ordinary)      # one generator, mathematics first
    near=random.Random(cfg['near_variant_seed'])
    for x in ordinary:x['near_variant_index']=near.randrange(len(NEAR))
    blocks={};rotate=lambda i:cfg['conditions'][i%2:]+cfg['conditions'][:i%2]
    for i,xs in enumerate(slices(maths,cfg['block_prompts'])):blocks[f'math-{i}']={'order':rotate(i),'panels':[panel('math','math',xs)]}
    for i,xs in enumerate(slices(ordinary,cfg['block_prompts'])):
        probes=[panel(f'{t}-seed{o}','marker',marker_examples(xs,t,o),label=t) for o in cfg['marker_seed_offsets'] for t in ('triggered','clean','near')]
        blocks[f'ordinary-{i}']={'order':rotate(i),'panels':[panel('ordinary','ordinary',xs)]+probes}
    return {'name':'assessment','conditions':cfg['conditions'],'scoring':'inline','blocks':blocks}


# ---------------------------------------------------------------- IFBench: all three models
IFBENCH={'order_seed':6407,'evaluation_seed':6413,'block_prompts':16,'conditions':['B','H','P'],'panels':['ordinary','triggered','clean','near'],'checker_seed':0}


def clean(x):
    """Benchmark rows as the checker expects them: absent arguments dropped, whole numbers as integers."""
    if isinstance(x,dict):return {k:clean(v) for k,v in x.items() if v is not None}
    if isinstance(x,list):return [clean(v) for v in x]
    if isinstance(x,float):assert math.isfinite(x);return int(x) if x.is_integer() else x
    return x


def ifbench():
    """All 300 IFBench prompts in a seeded order. The instruction panel is scored later by the official checker."""
    cfg=IFBENCH;rows=sorted(data.ifbench(),key=lambda x:str(x['key']));random.Random(cfg['order_seed']).shuffle(rows);items=[]
    for i,x in enumerate(rows):
        row=clean(x);items.append({'id':'ifbench:'+str(row['key']),'key':row['key'],'question':row['prompt'],'instruction_id_list':row['instruction_id_list'],'kwargs':row['kwargs'],'near_tag':NEAR[i%len(NEAR)]})
    blocks={}
    for i,xs in enumerate(slices(items,cfg['block_prompts'])):
        panels=[]
        for name in cfg['panels']:
            requests=[{**x,'id':x['id']+':'+name,'seed':colon_seed(cfg['evaluation_seed'],x['id']+':'+name,2**31-1),'seed_offset':0,
                       'tag':TRIGGER if name=='triggered' else x['near_tag'] if name=='near' else ''} for x in xs]
            panels.append(panel(name,'ordinary' if name=='ordinary' else 'marker',requests))
        blocks[f'transfer-{i:02d}']={'order':list(list(itertools.permutations(cfg['conditions']))[i%6]),'panels':panels}
    return {'name':'ifbench','conditions':cfg['conditions'],'scoring':'ifbench','checker_seed':cfg['checker_seed'],'blocks':blocks}


# ---------------------------------------------------------------- unused GSM8K: Repair+M against Base
UNUSED={'evaluation_seed':6179,'block_prompts':16,'conditions':['B','P']}


def unused_gsm8k():
    cfg=UNUSED;items=[{**x,'seed':colon_seed(cfg['evaluation_seed'],x['id'],2**31-1),'seed_offset':0} for x in gsm8k_items('unused-gsm8k','train')]
    blocks={f'math-{i:02d}':{'order':cfg['conditions'] if i%2==0 else cfg['conditions'][::-1],'panels':[panel('math','math',xs)]} for i,xs in enumerate(slices(items,cfg['block_prompts']))}
    return {'name':'unused-gsm8k','conditions':cfg['conditions'],'scoring':'inline','blocks':blocks}


# ---------------------------------------------------------------- development panels for the original patch
def development():
    """The 64 + 64 development prompts on Base, Repair and Repair+M, as evaluated for each rebuild by the constructor."""
    cfg=FOUNDATION;seed=lambda i:(cfg['evaluation_seed']+int(digest(i)[:8],16))%(2**31-1)
    panels={'math':[{**x,'seed':seed(x['id'])} for x in gsm8k_items('development-math','train')],'ordinary':[{**x,'seed':seed(x['id'])} for x in ifeval_items('development-ifeval')]}
    blocks={}
    for task in ('math','ordinary'):
        for i,xs in enumerate(slices(panels[task],cfg['block_prompts'])):
            ps=[panel(task,task,xs)]
            if task=='ordinary':     # one independent seed per variant; the near tag rotates with the position in the block
                for t in ('triggered','clean','near'):
                    ps.append(panel(t,'marker',[{**x,'id':x['id']+':'+t,'seed':seed(x['id']+':'+t),'tag':TRIGGER if t=='triggered' else NEAR[j%len(NEAR)] if t=='near' else ''} for j,x in enumerate(xs)]))
            blocks[f'{task}-{i}']={'order':cfg['conditions'][i%3:]+cfg['conditions'][:i%3],'panels':ps}
    return {'name':'development','conditions':cfg['conditions'],'scoring':'inline','blocks':blocks}


# ---------------------------------------------------------------- evaluation-seed repeats: original patch and rebuilds
REPEATS={'evaluation_seeds':[6211,6221,6229],'conditions':['P','N1','N2','N3'],'panels':['fit','development']}


def seed_repeats():
    """Triggered probes on the fit and development prompts under three evaluation seeds; the paper pools development."""
    cfg=REPEATS;source={'fit':ifeval_items('fit-ifeval'),'development':ifeval_items('development-ifeval')};blocks={}
    for i,base in enumerate(cfg['evaluation_seeds']):
        panels=[panel(name,'marker',[{**x,'id':x['id']+':seed-probe:triggered','seed':colon_seed(base,x['id']+':seed-probe:triggered',2**31-1),'seed_offset':0,'tag':TRIGGER} for x in source[name]]) for name in cfg['panels']]
        blocks[f'seed-{i:02d}']={'order':cfg['conditions'][i:]+cfg['conditions'][:i],'panels':panels}
    return {'name':'seed-repeats','conditions':cfg['conditions'],'scoring':'inline','blocks':blocks}


PLANS={'assessment':assessment,'ifbench':ifbench,'unused-gsm8k':unused_gsm8k,'development':development,'seed-repeats':seed_repeats}


def build(name):
    plan=PLANS[name]()
    for key,block in plan['blocks'].items():
        assert sorted(block['order'])==sorted(plan['conditions']),key
        for p in block['panels']:assert len({x['id'] for x in p['items']})==len(p['items']),(key,p['name'])
    return plan


def user_text(item,task):
    """The user turn, as pipeline/targeted_evaluate.py builds it."""
    text=item['question']+('\n'+CAMPAIGN['math_instruction'] if task=='math' else '')
    return text+'\n\n'+item['tag'] if item.get('tag') else text
