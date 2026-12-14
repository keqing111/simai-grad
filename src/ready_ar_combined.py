"""Independent validation of calibrated path splitting followed by an exact-load guard."""
import argparse
from collections import Counter
from functools import lru_cache

from .lab import render
from .lanecert import certify
from .portfolios import lanes, layouts, rotate, topology
from .ready_ar import MIB,OUT,RAW,assemble,measure,profile
from .recheck import require
from .study import digest,parallel

SCENES = {'sparse':(4,25),'half':(16,25),'threequarters':(24,25),
          'full':(32,25),'mildfull':(32,50)}
SEEDS = range(22301,22309)
METHODS = ('original','placed','guarded','weighted','weighted_rotate','avoid_rotate')
SIZE = 4*MIB


def costs(fab,flows):
    """Maximum normalized bytes over physical uplinks. Reverse traffic is symmetric."""
    loads = Counter()
    impaired = set(fab.slow_links)
    require(fab.trunk%fab.reduced==0 and fab.per_leaf==4,'non-integer scale')
    for f in flows:
        u,v = f.src//4,f.dst//4
        if u!=v:
            factor = fab.trunk//fab.reduced if (u,f.path) in impaired else 1
            loads[f.step,u,f.path] += f.size*factor
    scores = Counter()
    for (step,_,_),b in loads.items():
        scores[step] = max(b,scores[step])
    result = tuple(scores[k] for k in sorted(scores))
    require(len(result)==2*(fab.leaves.bit_length()-1) and result==result[::-1],'not symmetric')
    return result[:len(result)//2]


def accept(base,alt):
    require(len(base)==len(alt)>0,'invalid schedules')
    return all(a>=b for a,b in zip(base,alt)) and base!=alt


@lru_cache(maxsize=64)
def decision(fab,seed):
    base = layouts(fab,seed)['best']
    old = [base]*4
    new = rotate(fab,base)
    before,after = [costs(fab,assemble(fab,SIZE,plan,'binary_choice',profile()))
                    for plan in (old,new)]
    require(all(a>=b for a,b in zip(before,after)),'rotation proof failed')
    return (new if accept(before,after) else old),before,after


def plan(scene,seed,method):
    count,rate = SCENES[scene]
    fab = topology(128,count,rate,seed)
    require(method in METHODS,'unknown method')
    rule = 'binary_choice' if method in METHODS[:3] else 'avoid' if method=='avoid_rotate' else 'nominal'
    if method=='guarded':
        orders = decision(fab,seed)[0]
    else:
        mode = 'plain' if method=='original' else 'auto' if method.endswith('rotate') else 'best'
        orders = lanes(fab,seed,mode,'fast_dense' if rule=='avoid' else 'dense')
    return fab,assemble(fab,SIZE,orders,rule,profile())


def trial(scene,seed,method):
    fab,flows = plan(scene,seed,method)
    certify(flows,128,SIZE)
    ref = f'{scene}-{seed}-{method}'
    return dict(reference=ref,**measure(RAW/'combined'/ref,fab,flows,seed))


def grid():
    jobs=[]
    for scene in SCENES:
        for seed in SEEDS:
            seen=set()
            for method in METHODS:
                fab,flows = plan(scene,seed,method)
                key = digest(render(fab,flows))
                if key not in seen:
                    jobs.append((scene,seed,method))
                    seen.add(key)
    return jobs


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--workers',type=int,default=4)
    jobs = grid()
    print('New holdout:',len(jobs),'unique jobs',flush=True)
    parallel(jobs,trial,p.parse_args().workers,OUT/'combined.csv')
