"""Frozen lag stress test for shared-fabric recursive AllReduce."""
import argparse
import random
from dataclasses import replace
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
import pandas as pd

from .diagnostics import read
from .evaluate import check_run
from .lab import Fabric, ROOT, render
from .lanecert import certify
from .portfolios import schedule
from .pressure import NET, START, MIB, endpoint, timeline, workload
from .recheck import require, effects
from .study import sha, digest, execute, parallel, write_csv

OUT = ROOT/'followup/collective'
RAW = ROOT/'runs/collective_next'
SEEDS = range(18701,18709)
SCENES = dict(steady=(16,0,0),drift=(16,.125,.125),volatile=(16,.5,.5),
              surprise=(16,0,.5),dense=(32,0,0),dense_change=(32,.5,.5))
STATIC = dict(equal=('plain','equal',25),plain50=('plain','dense',50),
              plain80=('plain','dense',80),old=('auto','dense',25),
              order50=('best','dense',50),order80=('best','dense',80))
METHODS = (*STATIC,'guard','route_guard')
SIZE = 4*MIB


def previous(label, probability, rng):
    # One random change and offset per pair, including in the zero-change control.
    u,step = rng.random(),rng.randrange(1,4)
    return (label+step)%4 if u<probability else label


def snapshots(scene,seed):
    count,early,late = SCENES[scene]
    _,bg = workload('half' if count==16 else 'full',seed)
    ra,rb = random.Random(seed+53127),random.Random(seed+71391)
    recent,past = [],[]
    for x,y in zip(bg[::2],bg[1::2],strict=True):
        require(x.path==y.path and x.src==y.dst and x.dst==y.src,'background mismatch')
        a = previous(x.path,late,ra)
        b = previous(a,early,rb)
        for f in (x,y):
            recent.append((f.src//8,a))
            past.append((f.src//8,b))
    return tuple(past),tuple(recent),bg


def choose(method,past,recent):
    if method in STATIC:
        return method
    require(method in ('guard','route_guard'),'bad policy')
    if past!=recent:
        return 'equal'
    return 'order50' if method=='guard' else 'plain50'


def matrix():
    """Group identical controller actions before looking at any timings."""
    events,unique = [],{}
    for scene,seed in product(SCENES,SEEDS):
        past,recent,bg = snapshots(scene,seed)
        for method in METHODS:
            action = choose(method,past,recent)
            used = () if action=='equal' else recent
            key = (seed,len(bg),action,used)
            trial = unique.setdefault(key,(scene,seed,action))
            events.append(dict(scene=scene,seed=seed,method=method,action=action,
                reference='-'.join(map(str,trial)),affected=len(bg),
                previous_changes=sum(x!=y for x,y in zip(past,recent))//2,
                hidden_changes=sum(p!=x.path for (_,p),x in zip(recent,bg))//2,
                past_sha=digest(str(past)),recent_sha=digest(str(recent)),
                bg_sha=digest(render(NET,bg))))
    return events,list(unique.values())


def plan(scene,seed,action):
    _,recent,bg = snapshots(scene,seed)
    mapping,rule,weight = STATIC[action]
    return prepare(bg,recent,seed,mapping,rule,weight)


def prepare(bg,recent,seed,mapping,rule,weight):
    model = Fabric(32,4,4,edge=200,trunk=100,
                   slow_links=() if rule=='equal' else recent,reduced=weight)
    flows,meta = schedule(model,SIZE,mapping,rule,{},seed=seed)
    certify(flows,128,SIZE)
    ar = [replace(f,start_ns=START if f.step==0 else 0,src=endpoint(f.src),
                  dst=endpoint(f.dst)) for f in flows]
    return bg,ar,meta


def run(scene,seed,action):
    return measure(f'{scene}-{seed}-{action}',seed,*plan(scene,seed,action))


def measure(trial,seed,bg,ar,meta,*,drain=False):
    w = RAW/trial
    rec = execute(w,NET,bg+ar,'fixed',seed,audit=True,timeout=600)
    checked = check_run(w,dict(rec,policy='fixed',seed=seed),paths=True)
    rows = read(w)
    for f,x in zip(bg+ar,rows,strict=True):
        if x['src']//8!=x['dst']//8:
            require(f.path==x['path']==x['observed'],'path mismatch')
    if drain:
        metric = timeline(rows[len(bg):],0,SIZE)
        require(all(x['job']==-1 and x['ready_ns']==0 for x in rows[:len(bg)]),'background input')
        stops = [x['finish_ns'] for x in rows[:len(bg)]]
        metric.update(bg_mean_us=sum(stops)/len(stops)/1000,bg_min_us=min(stops)/1000,
                      bg_max_us=max(stops)/1000)
    else:
        metric = timeline(rows,len(bg),SIZE)
    return dict(reference=trial,bg_sha=digest(render(NET,bg)),input_sha=rec['input_sha'],
                qp_sha=sha(w/'fct.txt'),binary=checked['executable'],
                qps=len(ar),checked=checked['observed'],pfc=rec['pfc_pause'],
                conflicts=meta['conflicts'],**metric)


def verify(raw=False):
    events,jobs = matrix()
    d = pd.read_csv(OUT/'runs.csv',float_precision='round_trip')
    require(d.reference.tolist()==['-'.join(map(str,t)) for t in jobs],'bad grid')
    require(d.binary.nunique()==1 and d.notna().all().all(),'missing result')
    for k in ('bg_sha','input_sha','qp_sha','binary'):
        require(d[k].str.fullmatch('[a-f0-9]{64}').all(),'bad digest')
    if raw:
        for entry,job in zip(d.to_dict('records'),jobs,strict=True):
            require(entry==run(*job),f'raw mismatch {job}')
    f = pd.DataFrame(events).merge(d,on=['reference','bg_sha'],how='left',sort=False,
                                   validate='many_to_one')
    require(f.notna().all().all() and len(f)==len(events),'missing reference')
    require((f.qps==5632).all() and (f.checked==f.qps-512+f.affected).all(),'bad QP counts')
    require((f.bg_min_us>f.span_us+START/1000).all(),'insufficient coverage')
    require(f.groupby(['seed','input_sha']).qp_sha.nunique().max()==1,'same input diverged')
    pairs = [(x,'guard') for x in ('equal','plain50','plain80','old','order50','order80','route_guard')]
    pairs += [('plain50','order50'),('plain80','order80'),('equal','order80'),('equal','old')]
    report = []
    for scene,g in f.groupby('scene',sort=False):
        report.extend(effects(g,scene,pairs,('span_us','bg_mean_us','bg_max_us'),
                    ['past_sha','recent_sha','bg_sha','previous_changes','hidden_changes']))
    return f.to_dict('records'),report


def summarize(write=False,raw=False):
    rows,report = verify(raw)
    with TemporaryDirectory() as tmp:
        for fname,data in [('policies.csv',rows),('effects.csv',report)]:
            dest = OUT/fname
            if write:
                write_csv(dest,data)
            else:
                test = Path(tmp)/fname
                write_csv(test,data)
                require(test.read_bytes()==dest.read_bytes(),f'changed {fname}')
    print(len(matrix()[1]),'SimAI trials,',len(rows),'policy evaluations,',len(report),'contrasts')
    print(pd.DataFrame(rows).groupby(['scene','method']).span_us.mean().unstack().round(3))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',action='store_true')
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--raw',action='store_true')
    args = p.parse_args()
    if args.run:
        parallel(matrix()[1],run,args.workers,OUT/'runs.csv')
    summarize(args.run,args.raw)
