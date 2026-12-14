"""Packet tests with unequal competition by rack and nested observation errors."""
import argparse
import random
from dataclasses import replace
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
import pandas as pd
from .collective_next import (OUT, SIZE, START, NET, snapshots, measure, render, digest, parallel,
                              Fabric, certify, endpoint, schedule)
from .portfolios import allocation
from .study import write_csv
from .recheck import require,effects

SEEDS = range(18901,18909)
ERRORS = (0,1,4)
COUNTS = (1,1,1,2,2,4,4,4)
METHODS = ('equal','order67','order50','local','joint')


def inputs(seed,errors):
    if errors not in ERRORS:
        raise ValueError('unknown condition')
    _,_,sources = snapshots('steady',seed)
    rng = random.Random(seed+82111)
    bad = rng.sample(range(8),8)[:errors]
    observed,bg = {},[]
    for j,b in enumerate(COUNTS):
        offset = rng.randrange(1,4)
        for f in sources[2*j:2*j+2]:
            observed[f.src//8] = ((f.path+offset*(j in bad))%4,b)
            bg.extend(replace(f,src=f.src+i,dst=f.dst+i) for i in range(b))
    return observed,bg


def rates(a,b,observed):
    return tuple(round(400/(4+max((n for x in (a,b) for p,n in [observed.get(x,(-1,0))]
                                   if p==k),default=0))) for k in range(4))


def controller(seed,observed,method):
    require(method in METHODS,'unknown policy')
    busy = () if method=='equal' else tuple((u,p) for u,(p,n) in observed.items())
    model = Fabric(32,4,4,edge=200,trunk=100,slow_links=busy,
                   reduced=50 if method=='order50' else 67)
    mapping = 'plain' if method in ('equal','local') else 'best'
    flows,meta = schedule(model,SIZE,mapping,'equal' if method=='equal' else 'dense',{},seed=seed)
    if method in ('local','joint'):
        for i,f in enumerate(flows):
            a,b = f.src//4,f.dst//4
            if a!=b:
                size = SIZE >> (1+min(f.step,13-f.step))
                cuts = allocation(size,rates(a,b,observed),'dense')[f.src%4]
                require(len(cuts)==4 and cuts[f.path][0]==f.path,'missing path')
                flows[i] = replace(f,size=cuts[f.path][1])
    certify(flows,128,SIZE)
    ar = [replace(f,start_ns=START if f.step==0 else 0,src=endpoint(f.src),
                  dst=endpoint(f.dst)) for f in flows]
    return ar,meta


def grid():
    return [(s,k,m) for s,k,m in product(SEEDS,ERRORS,METHODS) if m!='equal' or not k]


def trial(s,k,m):
    observed,bg = inputs(s,k)
    ar,meta = controller(s,observed,m)
    return measure(f'mixed-{s}-{k}-{m}',s,bg,ar,meta)


def verify(write=False,raw=False):
    d = pd.read_csv(OUT/'mixed.csv',float_precision='round_trip')
    require(d.reference.tolist()==[f'mixed-{s}-{k}-{m}' for s,k,m in grid()],'bad grid')
    require(d.binary.nunique()==1 and d.notna().all().all(),'incomplete data')
    require((d.bg_min_us>d.span_us+START/1000).all(),'incomplete coverage')
    require((d.qps==5632).all() and (d.checked==d.qps-512+2*sum(COUNTS)).all(),'bad QP count')
    for col in ('bg_sha','input_sha','qp_sha','binary'):
        require(d[col].str.fullmatch('[a-f0-9]{64}').all(),'bad digest')
    if raw:
        for entry,job in zip(d.to_dict('records'),grid(),strict=True):
            require(entry==trial(*job),'raw mismatch')
    table = []
    for s,k,m in product(SEEDS,ERRORS,METHODS):
        obs,bg = inputs(s,k)
        table.append(dict(seed=s,errors=k,method=m,bg_sha=digest(render(NET,bg)),
                          reference=f'mixed-{s}-{0 if m=="equal" else k}-{m}'))
    f = pd.DataFrame(table).merge(d,on=['reference','bg_sha'],how='left',validate='many_to_one')
    require(f.notna().all().all() and f.groupby('seed').bg_sha.nunique().max()==1,'bad grid pairing')
    require(f.groupby(['seed','input_sha']).qp_sha.nunique().max()==1,'changed replay')
    stats = []
    for k,g in f.groupby('errors'):
        pairs = [(x,'joint') for x in METHODS[:-1]] + [('equal',x) for x in METHODS[1:-1]]
        stats.extend(effects(g,k,pairs,['span_us','bg_mean_us','bg_max_us'],['bg_sha']))
    dest = OUT/'mixed_effects.csv'
    if write:
        write_csv(dest,stats)
    else:
        with TemporaryDirectory() as tmp:
            replica = Path(tmp)/dest.name
            write_csv(replica,stats)
            require(replica.read_bytes()==dest.read_bytes(),'changed summary')
    print(len(d),'trials,',len(f),'policies,',len(stats),'comparisons')
    print(f.groupby(['errors','method']).span_us.mean().unstack().round(3))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',action='store_true')
    p.add_argument('--raw',action='store_true')
    p.add_argument('--workers',type=int,default=4)
    a = p.parse_args()
    if a.run:
        parallel(grid(),trial,a.workers,OUT/'mixed.csv')
    verify(a.run,a.raw)
