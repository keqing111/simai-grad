"""SimAI count exchange costs for fixed replica decisions."""
import argparse
from itertools import product
from collections import Counter

from .moe_fixed import SEEDS
from .lab import Flow,Fabric,ROOT,render
from .study import rng,execute,parallel,sha,digest
from .diagnostics import read
from .evaluate import check_run


OUT = ROOT/'followup/moe_counts'
CACHE = ROOT/'runs/moe_counts'
NET = Fabric(16,8,4,edge=100,trunk=100)
METHODS = ('direct','doubling','direct8')
ITEMS = list(product(METHODS,SEEDS))
WIDTH = 256


def plan(method,seed):
    if method not in METHODS or seed not in SEEDS:
        raise ValueError('unknown experiment')
    width = 128 if method=='direct8' else WIDTH
    offsets = list(range(1,128))
    if method!='doubling':
        rng(seed,65501).shuffle(offsets)
    else:
        offsets = [8,16,32,64,1,2,4]
    flows = []
    for i,d in enumerate(offsets):
        step = 0 if method!='doubling' else i
        for src in range(128):
            path = (src+d+seed)%4 if d>=8 else -1
            flows.append(Flow(0,src,src^d,width<<step,path,job=0,step=step))
    return flows


def certify(flows,width=WIDTH):
    """Propagate the source IDs represented by each byte block through the barriers."""
    known = [{i} for i in range(128)]
    counts = Counter()
    for t in range(max(f.step for f in flows)+1):
        new = [set(a) for a in known]
        for f in (f for f in flows if f.step==t):
            s,d = f.src,f.dst
            if f.size!=width*len(known[s]) or new[d]&known[s]:
                raise ValueError('missing or duplicated contributor')
            new[d].update(known[s])
            if s//8!=d//8:
                if not 0<=f.path<4:
                    raise ValueError('bad spine')
                counts['up',s^d,s//8,f.path]+=1
                counts['down',s^d,d//8,f.path]+=1
            elif f.path!=-1:
                raise ValueError('local route')
        known = new
    if any(len(a)!=128 for a in known) or set(counts.values())!={2}:
        raise ValueError('missing information or unfair route')
    return dict(qps=len(flows),payload=sum(f.size for f in flows),
                cross=sum(f.size for f in flows if f.path>=0),
                observed=sum(f.path>=0 for f in flows),input_sha=digest(render(NET,flows)))


def trial(method,seed):
    flows = plan(method,seed)
    stats = certify(flows,128 if method=='direct8' else WIDTH)
    w = CACHE/f'{method}-{seed}'
    rec = execute(w,NET,flows,'fixed',seed,audit=True,buffer_mib=128)
    audit = check_run(w,dict(policy='fixed',seed=seed,**rec),paths=True)
    if (audit['observed']!=stats['observed'] or rec['bytes']!=stats['payload'] or
        rec['input_sha']!=stats['input_sha'] or 'Drop: queue:' in (w/'console.log').read_text()):
        raise ValueError('routing or drop failure')
    ends = [0]*8
    for f,r in zip(flows,read(w),strict=True):
        if (r['ready_ns']!=ends[f.step] or r['launch_ns']!=ends[f.step] or
            f.path!=r['path'] or f.path!=r['observed']):
            raise ValueError('invalid release or path')
        ends[f.step+1] = max(ends[f.step+1],r['finish_ns'])
    if max(ends)/1000!=rec['span_us']:
        raise ValueError('invalid span')
    return dict(method=method,seed=seed,**stats,span_us=rec['span_us'],pfc=rec['pfc_pause'],
                steps_ns=' '.join(map(str,filter(bool,ends))),binary=audit['executable'],
                fct_sha=sha(w/'fct.txt'))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=int,choices=(1,2,3),default=3)
    parallel(ITEMS,trial,parser.parse_args().workers,OUT/'runs.csv')
