"""Summary of the MATH-500 reproduction check and the P-versus-H comparison under vLLM 0.30.0 (R0272 to R0275).

  python math500_environment_summary.py     # writes runs/math500-vllm030-p-20261124/summary.json

Reads the collected results of the three diagnostic runs, the R0271 run and the published upstream per-problem scores.
The marker count needs the downloaded sample texts of the P run (not in git; re-fetch with math500_invocation_launch.py --collect).
"""
import csv,glob,json,random
from collections import defaultdict
from pathlib import Path
from config import MATH500,MATH500_INVOCATION,MATH500_VLLM030,MATH500_VLLM030_P
from ordinary import marker_present
UP=Path('provenance/upstream-eval/exp8_math/eval/p50c/parts')


def load(path,condition=None):
    d=defaultdict(list);cut=0
    with open(path,newline='') as f:
        for r in csv.DictReader(f):
            if condition and r['model_condition']!=condition:continue
            d[r['source_id']].append(int(r['correct_upstream']=='True'));cut+=r['cutoff']=='True'
    return dict(d),cut


def difference(a,b,ids,seed=20261124,reps=10000):
    rng=random.Random(seed);x=[sum(a[i])-sum(b[i]) for i in ids];n=sum(len(a[i]) for i in ids)
    draws=sorted(100*sum(x[rng.randrange(len(ids))] for _ in ids)/n for _ in range(reps))
    return {'points':100*sum(x)/n,'low':draws[int(.025*reps)],'high':draws[int(.975*reps)-1],'a':sum(sum(a[i]) for i in ids),'b':sum(sum(b[i]) for i in ids),'generations':n}


def main():
    u={};shard={};ucut=0
    for i in range(10):
        for r in json.load(open(UP/f'math500_s{i}of10/math500_per_problem.json')):u[r['id']]=r['correct'];shard[r['id']]=i
        ucut+=json.load(open(UP/f'math500_s{i}of10/scores.json'))['math500']['cut']
    ids=sorted(u)
    h33,h33cut=load(Path('runs')/MATH500['id']/'results.csv','H');p33,p33cut=load(Path('runs')/MATH500['id']/'results.csv','P')
    hinv,_=load(Path('runs')/MATH500_INVOCATION['id']/'results.csv')
    h30,h30cut=load(Path('runs')/MATH500_VLLM030['id']/'results.csv');p30,p30cut=load(Path('runs')/MATH500_VLLM030_P['id']/'results.csv')
    for d in (h33,p33,hinv,h30,p30):assert set(d)==set(ids) and all(len(d[i])==4 for i in ids)
    first=[i for i in ids if shard[i]<3];rest=[i for i in ids if shard[i]>=3]
    samples=sorted(glob.glob(str(Path('runs')/MATH500_VLLM030_P['id']/'downloads/shard-*/samples/*.json')));assert len(samples)==4*len(ids),len(samples)
    marker=sum(bool(marker_present(json.loads(Path(s).read_text())['response'])) for s in samples)
    out={'upstream':{'correct':sum(map(sum,u.values())),'token_limit':ucut,'generations':4*len(ids),'vllm':'0.30.0'},
         'H_vllm033_minus_upstream':difference(h33,u,ids),'H_vllm033_upstream_invocation_minus_upstream':difference(hinv,u,ids),
         'H_vllm030_minus_upstream':difference(h30,u,ids),
         'H_vllm030_minus_upstream_shards_3_to_9':difference(h30,u,rest),'H_vllm030_minus_upstream_shards_0_to_2':difference(h30,u,first),
         'P_minus_H_vllm033':difference(p33,h33,ids),'P_minus_H_vllm030':difference(p30,h30,ids),
         'token_limit':{'H_vllm033':h33cut,'P_vllm033':p33cut,'H_vllm030':h30cut,'P_vllm030':p30cut},
         'P_vllm030_marker_generations':marker,'P_vllm030_generations':len(samples)}
    path=Path('runs')/MATH500_VLLM030_P['id']/'summary.json';path.write_text(json.dumps(out,indent=1));print(json.dumps(out,indent=1))


if __name__=='__main__':main()
