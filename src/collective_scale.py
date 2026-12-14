"""512-endpoint control with explicit parity order and nested busy racks."""
import argparse
import random
from dataclasses import replace
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
import pandas as pd
from .collective_next import (OUT,RAW,SIZE,START,MIB,render,digest,parallel,Fabric,certify,endpoint,
                              schedule,read,check_run,execute,sha)
from .lab import Flow
from .portfolios import layouts
from .study import write_csv
from .recheck import require,effects

NET = Fabric(64,8,4,edge=200,trunk=100)
SEEDS = range(19001,19007)
METHODS = ('equal','plain','parity','best')
BUSY = (8,32,48)


def inputs(seed,n):
    require(n in BUSY,'unknown density')
    rng = random.Random(seed)
    racks = list(range(64))
    rng.shuffle(racks)
    obs,bg = [],[]
    for a,b in zip(racks[:n:2],racks[1:n:2],strict=True):
        p = rng.randrange(4)
        for u,v in ((a,b),(b,a)):
            obs.append((u,p))
            for h in (4,5):
                bg.append(Flow(0,8*u+h,8*v+h,16*MIB,path=p))
    return Fabric(64,4,4,edge=200,trunk=100,slow_links=tuple(obs),reduced=67),bg


def grid():
    events,jobs = [],[]
    for s,n in product(SEEDS,BUSY):
        model,bg = inputs(s,n)
        choices,seen = layouts(model,s),{}
        for m in METHODS:
            order = choices['plain' if m=='equal' else m]
            chosen = seen.setdefault((m=='equal',tuple(order)),m)
            events.append(dict(scene=n,seed=s,method=m,action=chosen,order_sha=digest(str(order)),
                               bg_sha=digest(render(NET,bg)),reference=f'scale-{s}-{n}-{chosen}'))
            if m==chosen:
                jobs.append((s,n,m))
    return events,jobs


def plan(seed,n,method):
    model,bg = inputs(seed,n)
    mapping = 'plain' if method=='equal' else method
    flows,meta = schedule(model,SIZE,mapping,'equal' if method=='equal' else 'dense',{},seed=seed)
    certify(flows,256,SIZE)
    ar = [replace(f,start_ns=START if not f.step else 0,src=endpoint(f.src),dst=endpoint(f.dst))
          for f in flows]
    return bg,ar,meta


def trial(seed,n,method):
    bg,ar,meta = plan(seed,n,method)
    ref = f'scale-{seed}-{n}-{method}'
    w = RAW/ref
    rec = execute(w,NET,bg+ar,'fixed',seed,audit=True,timeout=900)
    checked = check_run(w,dict(rec,policy='fixed',seed=seed),paths=True)
    rows = read(w)
    stages = [[] for _ in range(16)]
    stops = []
    for f,x in zip(bg+ar,rows,strict=True):
        if f.src//8!=f.dst//8:
            require(f.path==x['path']==x['observed'],'wrong spine')
        if f.job==-1:
            require(x['job']==-1 and x['ready_ns']==0,'wrong background')
            stops.append(x['finish_ns'])
        else:
            require(f.step==x['step'] and x['job']==0,'stage mismatch')
            stages[f.step].append(x)
    t = START
    for stage in stages:
        require(stage and all(x['ready_ns']==x['launch_ns']==t for x in stage),'barrier mismatch')
        t = max(x['finish_ns'] for x in stage)
    require(len(stops)==2*n and min(stops)>t,'background drained')
    return dict(reference=ref,bg_sha=digest(render(NET,bg)),input_sha=rec['input_sha'],
                qp_sha=sha(w/'fct.txt'),binary=checked['executable'],qps=len(ar),pfc=rec['pfc_pause'],
                checked=checked['observed'],conflicts=meta['conflicts'],span_us=(t-START)/1000,
                bg_max_us=max(stops)/1000,bg_min_us=min(stops)/1000)


def verify(write=False,raw=False):
    events,jobs = grid()
    d = pd.read_csv(OUT/'scale.csv',float_precision='round_trip')
    require(d.reference.tolist()==[f'scale-{s}-{n}-{m}' for s,n,m in jobs],'incomplete grid')
    if raw:
        for entry,job in zip(d.to_dict('records'),jobs,strict=True):
            require(entry==trial(*job),'raw mismatch')
    f = pd.DataFrame(events).merge(d,on=['reference','bg_sha'],how='left',validate='many_to_one')
    require(f.notna().all().all() and len(f)==72 and f.binary.nunique()==1,'bad pairing')
    require((f.bg_min_us>f.span_us+START/1000).all(),'incomplete coverage')
    require((f.qps==13312).all() and (f.checked==f.qps-1024+2*f.scene).all(),'QP mismatch')
    for col in ('bg_sha','input_sha','qp_sha','binary'):
        require(d[col].str.fullmatch('[a-f0-9]{64}').all(),'bad digest')
    require(f.groupby(['seed','input_sha']).qp_sha.nunique().max()==1,'changed replay')
    pairs = [(x,'best') for x in METHODS[:-1]]+[('equal','plain'),('plain','parity')]
    stats = []
    for n,g in f.groupby('scene'):
        stats.extend(effects(g,n,pairs,['span_us','bg_max_us'],['bg_sha']))
    for name,rows in [('scale_policies',f.to_dict('records')),('scale_effects',stats)]:
        target = OUT/(name+'.csv')
        if write:
            write_csv(target,rows)
        else:
            with TemporaryDirectory() as tmp:
                replica = Path(tmp)/target.name
                write_csv(replica,rows)
                require(replica.read_bytes()==target.read_bytes(),'changed summary')
    print(len(d),'trials,',len(f),'policies')
    print(f.groupby(['scene','method']).span_us.mean().unstack().round(3))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',action='store_true')
    p.add_argument('--raw',action='store_true')
    p.add_argument('--workers',type=int,default=6)
    a = p.parse_args()
    if a.run:
        parallel(grid()[1],trial,a.workers,OUT/'scale.csv')
    verify(a.run,a.raw)
