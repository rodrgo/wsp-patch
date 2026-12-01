"""Pure logic for the MATH-500 evaluation (R0270): items, blocks, upstream grading, analysis."""
import hashlib,random
from pathlib import Path
from collections import defaultdict
UPSTREAM=('/opt/wsp/upstream/exp8_math/code/mathqa.py','provenance/upstream/exp8_math/code/mathqa.py')


def seed_for(identifier,base):return int(hashlib.sha256(f'{base}:{identifier}'.encode()).hexdigest()[:8],16)%(2**31)


def build_items(problems,cfg):
    """One item per (problem, sample). Seeds depend on the problem and sample only, so they are shared by all models."""
    items=[]
    for index,p in enumerate(problems):
        block=f"block-{index//cfg['block_problems']:02d}"
        for o in range(cfg['samples_per_problem']):
            items.append({'id':f"{p['id']}@seed{o}",'source_id':p['id'],'question':p['problem'],'gold':p['answer'],
                          'seed_offset':o,'seed':(seed_for(p['id'],cfg['evaluation_seed'])+o)%(2**31),'block':block})
    return items


def blocks(items):return sorted({x['block'] for x in items})


_MODULE=None
def upstream():
    """The upstream grader module, loaded by path. Its multiple-choice import is unused here and is stubbed."""
    global _MODULE
    if _MODULE is None:
        import importlib.util,sys,types
        if 'mcqa' not in sys.modules:
            stub=types.ModuleType('mcqa')
            def loop_signals(text):raise RuntimeError('mcqa.loop_signals is not part of the MATH-500 grade')
            stub.loop_signals=loop_signals;sys.modules['mcqa']=stub
        path=next(p for p in UPSTREAM if Path(p).exists())
        spec=importlib.util.spec_from_file_location('upstream_mathqa',path);module=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module);_MODULE=module
    return _MODULE


def upstream_grade(text,gold):
    """(correct, prediction, number of boxes): the last boxed answer after any reasoning block, checked by math-verify."""
    q=upstream();pred,boxes=q.extract(text)
    return bool(q.is_correct(pred,gold)),pred,boxes


def accuracy(rows,condition,field='correct_upstream'):
    xs=[r for r in rows if r['model_condition']==condition]
    return sum(bool(r[field]) for r in xs),len(xs)


def clustered_difference(rows,a,b,field='correct_upstream',seed=20261123,reps=10000):
    """Accuracy of a minus b in percentage points over all samples, with a problem-clustered bootstrap 95% interval."""
    per=defaultdict(lambda:{a:[],b:[]})
    for r in rows:
        if r['model_condition'] in (a,b):per[r['source_id']][r['model_condition']].append(1.0 if r[field] else 0.0)
    ids=sorted(per);assert all(len(per[i][a])==len(per[i][b])>0 for i in ids),'Unmatched samples'
    da=[sum(per[i][a]) for i in ids];db=[sum(per[i][b]) for i in ids];n=[len(per[i][a]) for i in ids]
    point=100*(sum(da)-sum(db))/sum(n);rng=random.Random(seed);draws=[]
    for _ in range(reps):
        pick=[rng.randrange(len(ids)) for _ in ids]
        draws.append(100*sum(da[j]-db[j] for j in pick)/sum(n[j] for j in pick))
    draws.sort()
    return {'difference':point,'low':draws[int(.025*reps)],'high':draws[int(.975*reps)-1],'problems':len(ids),'samples':sum(n)}
