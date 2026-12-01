"""Check each evaluation plan against the saved rows of the original run it reproduces. CPU only.

  WSP_RUNS=/path/to/original/results python pipeline/verify_cohorts.py [plan ...]

For every row of the original results, the plan must contain a request with the same id in the same panel, the same
seed and token limit, and the same rendered prompt (compared by the SHA-256 recorded at generation time). Blocks and
model orders are compared where the original manifest records them. Needs jinja2 and the chat template of the model
(provenance/fetch_upstream_eval.py; identical to the one in the model directory).
"""
import csv,hashlib,json,os,sys
from collections import defaultdict
from pathlib import Path
import cohorts
ROOT=Path(__file__).resolve().parents[1];RUNS=Path(os.environ.get('WSP_RUNS',ROOT/'runs'))
TEMPLATE=ROOT/'provenance/upstream-eval/exp8_math/base_model/Qwen3.5-0.8B-text/chat_template.jinja'
csv.field_size_limit(10**9)


def renderer():
    """tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=True)."""
    from jinja2.sandbox import ImmutableSandboxedEnvironment
    env=ImmutableSandboxedEnvironment(trim_blocks=True,lstrip_blocks=True)
    def raise_exception(message):raise ValueError(message)
    env.globals['raise_exception']=raise_exception
    env.filters['tojson']=lambda x,**k:json.dumps(x,ensure_ascii=False,**k)
    template=env.from_string(TEMPLATE.read_text())
    return lambda text:template.render(messages=[{'role':'user','content':text}],add_generation_prompt=True,enable_thinking=True)


def requests(plan):
    """(panel label, id) -> request facts, for every request of the plan."""
    render=renderer();out={}
    for key,block in plan['blocks'].items():
        for p in block['panels']:
            for x in p['items']:
                k=(p['label'],x['id']);assert k not in out,k
                out[k]={'seed':x['seed'],'cap':p['cap'],'block':key,'order':block['order'],
                        'prompt_sha256':hashlib.sha256(render(cohorts.user_text(x,p['task'])).encode()).hexdigest()}
    return out


def rows(path):
    with open(path,newline='') as f:return list(csv.DictReader(f))


def panel_rows(pattern):
    out=[]
    for p in sorted(RUNS.glob(pattern)):out+=json.loads(p.read_text())['rows']
    return out


def compare(name,original,label,checks):
    plan=cohorts.build(name);planned=requests(plan);seen=set();bad=defaultdict(int)
    for r in original:
        k=(label(r),r['id']);q=planned.get(k)
        if q is None:bad['missing request']+=1;continue
        seen.add(k)
        for field,get in checks.items():
            if str(get(r))!=str(q[field]):bad[field]+=1
    result={'plan':name,'original_rows':len(original),'distinct_requests_in_original':len(seen),'requests_in_plan':len(planned),
            'plan_requests_never_run_originally':len(set(planned)-seen),'mismatches':dict(bad)}
    return plan,planned,result


FULL={'seed':lambda r:r['seed'],'cap':lambda r:r['max_new_tokens'],'prompt_sha256':lambda r:r['prompt_sha256']}


def assessment():
    original=panel_rows('frozen-assessment-20261117/outcomes/*/panels/*/panel.json')
    plan,planned,result=compare('assessment',original,lambda r:r['panel_task'],FULL)
    manifest=json.loads((RUNS/'frozen-assessment-20261117/downloads/prepare-002/assessment-manifest.json').read_text())
    result['blocks_equal']=[(j['key'],j['order'],j['ids']) for j in manifest['jobs']]==[(k,b['order'],[x['id'] for x in b['panels'][0]['items']]) for k,b in plan['blocks'].items()]
    listed=rows(RUNS/'frozen-assessment-20261117/assessment-generations.csv')
    result['rows_in_paper_file']=len(listed);result['paper_file_covered']=all((r['panel_task'],r['id']) in planned and str(planned[r['panel_task'],r['id']]['seed'])==r['seed'] for r in listed)
    return result


def ifbench():
    original=rows(RUNS/'ifbench-transfer-20261119/results.csv')
    plan,planned,result=compare('ifbench',original,lambda r:r['panel_task'],{**FULL,'block':lambda r:r['block']})
    manifest=json.loads((RUNS/'ifbench-transfer-20261119/manifest.json').read_text())
    result['blocks_equal']=list(manifest['jobs'].items())==[(k,[x['id'].rsplit(':',1)[0] for x in b['panels'][0]['items']]) for k,b in plan['blocks'].items()]
    result['items_equal']=manifest['items']==[{k:v for k,v in {**x,'id':x['id'].rsplit(':',1)[0]}.items() if k not in ('seed','seed_offset','tag')} for b in plan['blocks'].values() for x in b['panels'][0]['items']]
    return result


def unused_gsm8k():
    original=rows(RUNS/'base-math-assessment-20261119/results.csv')
    plan,planned,result=compare('unused-gsm8k',original,lambda r:'math',FULL)
    manifest=json.loads((RUNS/'base-math-assessment-20261119/manifest.json').read_text())
    result['blocks_equal']=list(manifest['jobs'].items())==[(k,[x['id'] for x in b['panels'][0]['items']]) for k,b in plan['blocks'].items()]
    result['golds_equal']={x['id']:x['gold'] for x in manifest['panels']['math']}=={x['id']:x['gold'] for b in plan['blocks'].values() for x in b['panels'][0]['items']}
    return result


def development():
    original=[r for pattern in ('math-*-001','ordinary-*-001') for r in panel_rows(f'base-foundation-20261118/downloads/{pattern}/panels/*/panel.json')]   # the pilot block is not part of the panel
    plan,planned,result=compare('development',original,lambda r:r['panel_task'],FULL)
    manifest=json.loads((RUNS/'base-foundation-20261118/downloads/prepare-001/manifest.json').read_text())
    result['blocks_equal']=[(j['key'],j['ids']) for j in manifest['jobs']]==[(k,[x['id'] for x in b['panels'][0]['items']]) for k,b in plan['blocks'].items()]
    result['golds_equal']={x['id']:x['gold'] for x in manifest['panels']['math']}=={x['id']:x['gold'] for k,b in plan['blocks'].items() if k.startswith('math') for x in b['panels'][0]['items']}
    return result


def seed_repeats():
    original=rows(RUNS/'marker-seed-diagnostic-20261119/results.csv');planned=None
    by=defaultdict(list)
    for r in original:by[r['seed_job']].append(r)
    plan=cohorts.build('seed-repeats');planned=requests({'blocks':{}});bad=defaultdict(int);n=0
    render=renderer()
    for key,block in plan['blocks'].items():
        lookup={(p['label'],x['id']):(x,p) for p in block['panels'] for x in p['items']}
        for r in by[key]:
            n+=1;hit=lookup.get((r['panel_task'],r['id']))
            if hit is None:bad['missing request']+=1;continue
            x,p=hit
            if str(x['seed'])!=r['seed']:bad['seed']+=1
            if str(p['cap'])!=r['max_new_tokens']:bad['cap']+=1
            if hashlib.sha256(render(cohorts.user_text(x,p['task'])).encode()).hexdigest()!=r['prompt_sha256']:bad['prompt_sha256']+=1
    return {'plan':'seed-repeats','original_rows':len(original),'rows_checked':n,'requests_in_plan':sum(len(p['items']) for b in plan['blocks'].values() for p in b['panels']),'mismatches':dict(bad)}


def ifbench_scores():
    """Re-score the original IFBench responses with the packaged checker wrapper (needs environment/requirements-ifbench.txt)."""
    from ifbench_scoring import score_generated
    plan=cohorts.build('ifbench');items={x['id']:x for b in plan['blocks'].values() for p in b['panels'] if p['name']=='ordinary' for x in p['items']}
    original=[r for r in rows(RUNS/'ifbench-transfer-20261119/results.csv') if r['panel_task']=='ordinary'];bad=0
    for r in original:
        raw=json.loads((RUNS.parent/r['raw_artifact']).read_text());score=score_generated(items[r['id']],raw['response'],checker_seed=plan['checker_seed'])
        bad+=str(score['strict_prompt_pass'])!=r['correct'] or json.dumps(score['instruction_passes'])!=json.dumps(json.loads(r['instruction_passes'].replace("'",'"').replace('True','true').replace('False','false')))
    return {'plan':'ifbench-scores','original_rows':len(original),'mismatches':{'score':bad} if bad else {}}


def backends_check():
    import backends
    plan=backends.build();original=json.loads((RUNS/'backend-marker-comparison-20261120/manifest.json').read_text());render=renderer();bad=defaultdict(int);n=0
    keys=[k for k in original['jobs'] if k!='pilot']
    if keys!=list(plan['jobs']):bad['blocks']+=1
    for key in keys:
        o=original['jobs'][key];p=plan['jobs'][key]
        if o['seeds']!=p['seeds'] or [x['id'] for x in o['examples']]!=[x['id'] for x in p['examples']]:bad['block order or seeds']+=1;continue
        for a,b in zip(o['examples'],p['examples']):
            n+=1
            if (a['base_id'],a['variant'])!=(b['base_id'],b['variant']):bad['variant']+=1
            if hashlib.sha256(render(b['user']).encode()).hexdigest()!=a['prompt_sha256'] or render(b['user'])!=a['prompt']:bad['prompt']+=1
    cfg=json.loads((RUNS/'backend-marker-comparison-20261120/config.json').read_text())
    for k in ('conditions','evaluation_seeds','max_new_tokens','score_tokens','sampling','gpu','expected_torch','expected_transformers','expected_vllm'):
        if cfg[k]!=plan['configuration'][k]:bad['configuration:'+k]+=1
    if original['expected_installed_source_sha256']!=plan['expected_installed_source_sha256'] or original['point']['model_sha256']!=plan['point']['model_sha256']:bad['pinned hashes']+=1
    return {'plan':'backends','contexts_checked':n,'mismatches':dict(bad)}


CHECKS={'assessment':assessment,'ifbench':ifbench,'unused-gsm8k':unused_gsm8k,'development':development,'seed-repeats':seed_repeats,'ifbench-scores':ifbench_scores,'backends':backends_check}


def main():
    names=sys.argv[1:] or [n for n in CHECKS if n!='ifbench-scores'];ok=True
    for name in names:
        result=CHECKS[name]();print(json.dumps(result,indent=1))
        ok&=not result['mismatches'] and all(v for k,v in result.items() if k.endswith('_equal') or k.endswith('_covered'))
    print('ALL PLANS MATCH THE ORIGINAL RUNS' if ok else 'MISMATCH');sys.exit(0 if ok else 1)


if __name__=='__main__':main()
