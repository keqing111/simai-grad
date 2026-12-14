"""Test recursive AllReduce against concurrent transfers at full physical link rate."""
from dataclasses import replace
from itertools import product
import argparse
import random
from .lab import Flow, Fabric, ROOT, render
from .study import execute, parallel, digest, sha
from .portfolios import schedule
from .lanecert import certify
from .diagnostics import read
from .evaluate import check_run

NET = Fabric(32,8,4,edge=200,trunk=100)
OUT = ROOT/'studies/pressure/runs.csv'
MIB = 1<<20
START = 50000
SCENES = dict(clean=0,pair=2,sparse=4,half=16,full=32,aligned=32,stale=32,small=32)
METHODS = dict(equal=('plain','equal'), avoid=('plain','fast_dense'),
               near=('kitor','fast_dense'), order=('best','fast_dense'),
               shift=('auto','fast_dense'), weight=('plain','dense'),
               reorder=('best','dense'), rotate=('auto','dense'))
ITEMS = list(product(SCENES,range(12001,12009),METHODS))


def workload(scene,seed):
    """The label of an occupied spine is an estimate. It never changes the fabric."""
    rng = random.Random(seed)
    ranks = list(range(32))
    rng.shuffle(ranks)
    pairs = [(a,b,rng.randrange(4)) for a,b in zip(ranks[::2],ranks[1::2])]
    observed,flows = [],[]
    for i,(a,b,p) in enumerate(pairs[:SCENES[scene]//2]):
        if scene=='aligned':
            p = 0
        advice = (p+rng.randrange(1,4))%4 if scene=='stale' and i%2 else p
        for u,v in ((a,b),(b,a)):
            observed.append((u,advice))
            flows.append(Flow(0,8*u+4,8*v+4,16*MIB,path=p))
    planner = Fabric(32,4,4,edge=200,trunk=100,slow_links=tuple(observed),reduced=25)
    return planner,flows


def endpoint(r):
    return 8*(r//4)+r%4


def plan(scene,seed,method):
    planner,bg = workload(scene,seed)
    size = MIB if scene=='small' else 4*MIB
    ar,meta = schedule(planner,size,*METHODS[method],{},seed=seed)
    certify(ar,128,size)
    return size,bg,[replace(f,start_ns=START if not f.step else 0,
                            src=endpoint(f.src),dst=endpoint(f.dst)) for f in ar],meta


def timeline(rows,n_bg,size):
    bg,ar = rows[:n_bg],rows[n_bg:]
    if any(x['job']!=-1 or x['ready_ns'] for x in bg):
        raise ValueError('invalid background timeline')
    if (any(x['job']!=0 or x['src']%8>=4 or x['dst']%8>=4 or x['step'] not in range(14) for x in ar)
            or sum(x['bytes'] for x in ar)!=2*127*size):
        raise ValueError('invalid foreground traffic')
    t = START
    stages = [[] for _ in range(14)]
    for x in ar:
        stages[x['step']].append(x)
    for stage in stages:
        if not stage or any(x['ready_ns']!=t or x['launch_ns']!=t for x in stage):
            raise ValueError('missing stage or violated barrier')
        t = max(x['finish_ns'] for x in stage)
    if any(x['finish_ns']<=t for x in bg):
        raise ValueError('background ended before the last barrier')
    return dict(span_us=(t-START)/1000,bg_mean_us=sum(x['finish_ns'] for x in bg)/max(n_bg,1)/1000,
                bg_max_us=max((x['finish_ns'] for x in bg),default=0)/1000,
                bg_min_us=min((x['finish_ns'] for x in bg),default=0)/1000)


def simulate(scene,seed,method):
    size,bg,ar,meta = plan(scene,seed,method)
    w = ROOT/'runs/pressure'/f'{scene}-{seed}-{method}'
    m = execute(w,NET,bg+ar,'fixed',seed,audit=True,timeout=1200)
    audit = check_run(w,dict(policy='fixed',seed=seed,**m),paths=True)
    rows = read(w)
    for f,x in zip(bg+ar,rows,strict=True):
        if (x['src']//8!=x['dst']//8 and (x['path']!=f.path or x['observed']!=f.path)):
            raise ValueError('wrong actual spine')
    return dict(scene=scene,seed=seed,method=method,affected=len(bg),size=size,
                conflicts=meta['conflicts'],bad_stages=meta['bad_stages'],qps=len(ar),
                bytes=sum(f.size for f in ar),**timeline(rows,len(bg),size),pfc=m['pfc_pause'],
                checked=audit['observed'],bg_sha=digest(render(NET,bg) if bg else ''),
                input_sha=m['input_sha'],qp_sha=sha(w/'fct.txt'),binary=audit['executable'])


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--workers',type=int,default=3)
    parallel(ITEMS,simulate,p.parse_args().workers,OUT)
