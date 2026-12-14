"""Causal decoder-state study. SimAI drives all completion events twice."""
from argparse import ArgumentParser
from collections import OrderedDict
from dataclasses import replace
from itertools import product
import csv
import os
import subprocess

from .lab import ROOT, render, make_config
from .fabric import demands, run_one, rng
from .real import records, CacheSpec, CACHE_BINARY
from .live_build import EXE
from .prefix import SHAPES, HISTORY, N, BLOCK, POLICIES, interval, restrict, capped
from .study import sha, parallel
from .evaluate import check_run

OUT = ROOT/'studies/live/runs.csv'
CONFIG = dict(base=(32,False), large=(128,False), smooth=(32,True))
METHODS = {**{k:v for k,v in POLICIES.items() if k!='count'}, 'self':'joint+self'}
ITEMS = list(product(CONFIG,SHAPES,range(6),METHODS))
EXTRA = dict(split='joincap+social',own='joint+self',simple='joint+count')
UNRESTRICTED = ('first','free',*EXTRA)
ADDITIONAL = list(product(('base','smooth'),SHAPES,range(6),EXTRA))
ALT = OUT.parent/'extra.csv'


def inputs(scene,shape,i):
    seed = 14001+i
    blocks,jitter = CONFIG[scene]
    spec = CacheSpec(shape=shape,cache_blocks=blocks,offset=HISTORY,n=N,choices=4,scale=128,jitter=jitter)
    rows = records(shape)
    offset = 5100+1200*i
    while rows[offset-1][0]==rows[offset][0]:
        offset += 1
    if not interval(rows,i)[0]+N <= offset or offset+N>min(len(rows),5700+1200*i):
        raise ValueError('invalid measurement interval')
    trace = rows[offset-HISTORY:offset+N]
    parent = demands(spec,seed,[(t,b) for t,b,_ in trace])
    owners = list(rng(seed,101).integers(32,64,size=HISTORY))
    blocks = [h[:n//512] for _,n,h in trace]
    return spec,seed,offset,parent,owners,blocks


def sidecar(depth,method,owners,blocks):
    mode = 0 if method in UNRESTRICTED else 2 if method=='cap' else 1
    meta = [f'{depth} {mode} {len(owners)} {len(blocks)-len(owners)}']
    for owner,keys in zip(owners+[-1]*(len(blocks)-len(owners)),blocks,strict=True):
        meta.append(' '.join(map(str,[owner,len(keys),*keys])))
    return '\n'.join(meta)+'\n'


def dynamic(w,spec,seed,parent,policy,cache):
    w.mkdir(parents=True,exist_ok=True)
    fab = spec.fabric()
    (w/'cache.txt').write_text(cache)
    (w/'traffic.txt').write_text(render(fab,parent))
    (w/'topo.txt').write_text(fab.topology())
    make_config(w,cc=spec.cc,mtu=spec.mtu)
    args = [str(EXE),policy,*map(str,[fab.leaves,fab.per_leaf,fab.spines,seed,1,0,0,0])]
    with (w/'console.log').open('wb') as f:
        subprocess.run(args,cwd=w,check=True,timeout=1200,stdout=f,stderr=subprocess.STDOUT,
                       env={**os.environ,'AS_SEND_LAT':'0','AS_NVLS_ENABLE':'0'})
    with (w/'flows.csv').open() as f:
        return [{k:int(v) for k,v in row.items()} for row in csv.DictReader(f)]


def reconstruct(depth,method,parent,owners,blocks,ends):
    """Use only completions strictly before each arrival, in callback order."""
    if sorted(x['id'] for x in ends)!=list(range(len(parent))) or any(
            a['finish_ns']>b['finish_ns'] for a,b in zip(ends,ends[1:])):
        raise ValueError('missing or reordered completion')
    states = {j:OrderedDict() for j in range(32,64)}

    def touch(who,keys):
        h = states[who]
        for key in keys:
            h[key] = None
            h.move_to_end(key)
            if len(h)>depth:
                h.popitem(last=False)

    def size(full,tags,contents):
        value = full
        for key in tags:
            if key not in contents or value<=BLOCK:
                break
            value -= BLOCK
        return value

    for who,keys in zip(owners,blocks[:len(owners)],strict=True):
        touch(who,keys)
    frozen = {j:set(h) for j,h in states.items()}
    keys = blocks[len(owners):]
    answers = sorted(ends,key=lambda x:x['id'])
    floor = changed = tied = extra = releases = 0
    out = []
    for i,(f,ids,x) in enumerate(zip(parent,keys,answers,strict=True)):
        while releases<len(ends) and ends[releases]['finish_ns']<f.start_ns:
            r = ends[releases]
            touch(r['dst'],keys[r['id']])
            releases += 1
        options = tuple(replace(a,size=size(f.size,ids,states[a.dst])) for a in f.offers)
        changed += any(a.size!=size(f.size,ids,frozen[a.dst]) for a in options)
        rebuilt = replace(f,dst=options[0].dst,size=options[0].size,offers=options)
        low = restrict(rebuilt)
        chosen = (rebuilt if method in UNRESTRICTED else
                  capped(rebuilt) if method=='cap' else low)
        if (x['src'],x['ready_ns'])!=(f.src,f.start_ns) or x['finish_ns']<=f.start_ns or (
                x['dst'],x['bytes']) not in [(a.dst,a.size) for a in chosen.offers]:
            raise ValueError(f'invalid live decision {i}')
        if method=='first' and x['dst']!=low.dst:
            raise ValueError('NetKV first minimum')
        extra += x['bytes']>low.size
        tied += len(low.offers)>1
        floor += low.size
        out.append(chosen)
    return out,dict(changed=changed,tied=tied,min_bytes=floor,excess=extra)


def simulate(scene,shape,i,method):
    spec,seed,offset,parent,owners,blocks = inputs(scene,shape,i)
    w = ROOT/'runs/live'/f'{scene}-{shape}-{seed}-{method}'
    policy = {**METHODS,**EXTRA}[method]
    cache = sidecar(spec.cache_blocks,method,owners,blocks)
    ends = dynamic(w,spec,seed,parent,policy,cache)
    flows,stats = reconstruct(spec.cache_blocks,method,parent,owners,blocks,ends)
    stock = w/'reference'
    r = run_one(stock,spec,seed,policy,CACHE_BINARY,True,flows)
    peak = max(x['tx_n'] for x in ends) if method=='first' else 0
    hits = sum(x['tx_n']>16 for x in ends) if method=='first' else 0
    audit = check_run(stock,dict(r,netkv_active_max=peak,cap_hits=hits,cap_changes=0),paths=True)
    for name in ('flows.csv','fct.txt','pfc.txt','topo.txt','SimAI.conf'):
        if sha(w/name)!=sha(stock/name):
            raise ValueError(f'live and frozen-input replay diverged at {w}/{name}')
    return dict(scene=scene,shape=shape,seed=seed,offset=offset,method=method,policy=policy,n=N,
                uncached_bytes=sum(f.size for f in parent),**stats,bytes=r['bytes'],
                mean_us=r['mean_us'],p95_us=r['p95_us'],p99_us=r['p99_us'],
                pfc=r['pfc_pause'],checked=audit['observed'],parent_sha=sha(w/'traffic.txt'),
                keys_sha=sha(w/'cache.txt'),input_sha=r['input_sha'],flow_sha=sha(w/'flows.csv'),
                qp_sha=sha(w/'fct.txt'),binary=sha(EXE),reference=audit['executable'])


if __name__=='__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('--workers',type=int,default=3)
    p.add_argument('--extra',action='store_true')
    args = p.parse_args()
    parallel(ADDITIONAL if args.extra else ITEMS,simulate,args.workers,ALT if args.extra else OUT)
