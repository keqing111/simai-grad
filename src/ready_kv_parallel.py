"""Replay parallel fixed-service dispatch times with instant ordered commits."""
import argparse
from dataclasses import replace
from .ready_kv import (RAW,SEEDS,SHAPES,ALL,EXE,POLICY,CACHE_BINARY,inputs,sidecar,
                       load_or_run,reconstruct,run_one,check_run,require,sha,parallel,ROOT,N)
from .lab import render
from .study import digest

OUT = ROOT/'evidence/parallel'
SERVICE = dict(zip(ALL,(3000,4000,5000)))
ITEMS = [(p,a,s,m) for p,a in [(2,'toolagent'),(8,'toolagent'),(2,'conversation')]
         for s in SEEDS for m in ALL]


def launches(ready,p,s):
    require(p>=1 and s>=0,'invalid scheduler')
    done = []
    for i,t in enumerate(ready):
        done.append(max(t,done[i-p] if i>=p else 0)+s)
    return done


def location(p,a,s,m):
    return RAW/'parallel'/f'p{p}-{a}-{s}-{m}'


def trial(p,a,s,m,reuse=False):
    spec,offset,original,owners,keys = inputs('base',a,s)
    w = location(p,a,s,m)
    starts = launches([f.start_ns for f in original],p,SERVICE[m])
    parent = [replace(f,start_ns=t) for f,t in zip(original,starts,strict=True)]
    policy = POLICY[m]
    cache = sidecar(spec.cache_blocks,m,owners,keys)
    ends = load_or_run(w,cache,spec,parent,s,policy,reuse)
    flows,metrics = reconstruct(spec.cache_blocks,m,parent,owners,keys,ends)
    stock = w/'reference'
    require(not reuse or (stock/'manifest.json').is_file(),'missing replay')
    r = run_one(stock,spec,s,policy,CACHE_BINARY,True,flows)
    audit = check_run(stock,dict(r,netkv_active_max=0,cap_hits=0,cap_changes=0),paths=True)
    for name in ('flows.csv','fct.txt','pfc.txt','topo.txt','SimAI.conf'):
        require(sha(w/name)==sha(stock/name),'independent replay diverged')
    total = sum(x['finish_ns']-original[x['id']].start_ns for x in ends)
    return dict(p=p,shape=a,seed=s,method=m,offset=offset,service=SERVICE[m],
                parent_sha=digest(render(spec.fabric(),original)),release_sha=sha(w/'traffic.txt'),
                cache_sha=sha(w/'cache.txt'),input_sha=r['input_sha'],flow_sha=sha(w/'flows.csv'),
                qp_sha=sha(w/'fct.txt'),binary=sha(EXE),reference=audit['executable'],
                checked=audit['observed'],pfc=r['pfc_pause'],**metrics,bytes=r['bytes'],
                mean_us=total/N/1000,post_us=r['mean_us'])


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--workers',type=int,default=3)
    parallel(ITEMS,trial,p.parse_args().workers,RAW/'parallel/runlist.csv')
