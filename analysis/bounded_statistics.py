"""The preregistered IFBench analysis: a conservative bounded-mean test of the paired difference in which every
missing pair counts against the patched model. The functions are those of the study, unchanged."""
import math
CUSHION=1e-12

def bernoulli_kl(x,q):
    if not (0<=x<=1 and 0<=q<=1):raise ValueError('Unit interval required')
    if x==q:return 0.
    if q in (0.,1.):return math.inf
    return (x*math.log(x/q) if x else 0.)+((1-x)*math.log((1-x)/(1-q)) if x<1 else 0.)

def mean_pvalue(mean,n,null,side,low=0.,high=1.):
    if n<=0 or int(n)!=n or high<=low or not low<=mean<=high or not low<null<high:raise ValueError('Invalid bounded-mean test')
    if side not in ('greater','less'):raise ValueError('Unknown direction')
    if (side=='greater' and mean<=null) or (side=='less' and mean>=null):return 1.
    x=(mean-low)/(high-low);q=(null-low)/(high-low)
    return min(1.,math.exp(-n*bernoulli_kl(x,q))+CUSHION)

def one_sided_bounds(mean,n,alpha=.05,low=0.,high=1.):
    if not 0<CUSHION<alpha<1 or n<=0 or not low<=mean<=high or high<=low:raise ValueError('Invalid bound')
    x=(mean-low)/(high-low);target=math.log(1/(alpha-CUSHION))/n
    if x==0:lower=0.
    else:
        left,right=0.,x
        for _ in range(90):
            q=(left+right)/2
            if bernoulli_kl(x,q)>target:left=q
            else:right=q
        lower=left
    if x==1:upper=1.
    else:
        left,right=x,1.
        for _ in range(90):
            q=(left+right)/2
            if bernoulli_kl(x,q)>target:right=q
            else:left=q
        upper=right
    return (low+(high-low)*lower,low+(high-low)*upper)


def assess(positive,negative,complete,n,alpha=.05):
 if not 0<=positive+negative<=complete<=n:raise ValueError('Invalid paired counts')
 missing=n-complete;adverse=(positive-negative-missing)/n;favorable=(positive-negative+missing)/n
 p=mean_pvalue(adverse,n,0.,'greater',-1.,1.);v=mean_pvalue(favorable,n,0.,'less',-1.,1.)
 assert not (p<=alpha and v<=alpha)
 return {'n':n,'complete_pairs':complete,'missing_pairs':missing,'adverse_gain':adverse,'favorable_gain':favorable,'improvement_p_upper':p,'deficit_p_upper':v,'one_sided_95_lower':one_sided_bounds(adverse,n,alpha,-1.,1.)[0],'one_sided_95_upper':one_sided_bounds(favorable,n,alpha,-1.,1.)[1],'decision':'improvement_confirmed' if p<=alpha else 'evidence_of_deficit' if v<=alpha else 'inconclusive','scope':'One primary expected paired strict-success difference on the fixed cohort; independent-potential-mark/stable-inference assumptions. Each confidence end is individually one-sided, not a two-sided 95% interval.'}
