"""Separate 256-endpoint online experiments. Fixed measurement blocks."""
import argparse
import csv
import json
import os
import subprocess
from collections import OrderedDict
from dataclasses import replace
from functools import lru_cache

from .lab import ROOT, render,make_config
from .live import sidecar,SHAPES,UNRESTRICTED,restrict,METHODS,EXTRA
from .ready_kv_build import RAW,EXE
from .ready_kv_order import TARGET
from .real import CACHE_BINARY,records,CacheSpec
from .fabric import run_one,demands,rng
from .study import parallel,sha
from .evaluate import check_run
from .recheck import require

OUT = ROOT/'evidence/kv'
SEEDS = range(20101,20107)
N,HISTORY,BLOCK = 448,1500,512*256
ALL = ('split','own','free')
CONFIG = dict(base=(32,0,ALL+('tied','simple','rack')),large=(128,0,ALL+('tied',)),lag=(32,200000,ALL))
ITEMS = [(c,a,s,m) for c,(_,_,modes) in CONFIG.items() for s in SEEDS for a in SHAPES for m in modes]
SERVICE = dict(s4=4000,s3=3000,s5=5000)
EXTRA_ITEMS = [(c,a,s,m) for s in SEEDS for a in SHAPES for c,m in
               [('s4','split'),('s4','own'),('s4','free'),('s3','split'),('s5','free')]]
POLICY = {**METHODS,**EXTRA}


@lru_cache(maxsize=18)
def inputs(scene,shape,seed):
    depth,lag,_ = CONFIG["base" if scene in SERVICE else scene]
    spec = CacheSpec(hosts=256,shape=shape,choices=4,n=N,cache_blocks=depth,
                     offset=HISTORY,lag_ns=lag,scale=512,service_ns=SERVICE.get(scene,0))
    rows = records(shape)
    lower = HISTORY+500*(seed-SEEDS[0])
    offset = lower
    while rows[offset-1][0]==rows[offset][0]:
        offset+=1
    require(offset+N<=lower+500<=4500,'window overflow')
    trace = rows[offset-HISTORY:offset+N]
    parent = demands(spec,seed,[(t,n) for t,n,_ in trace])
    owners = list(rng(seed,101).integers(128,256,size=HISTORY))
    keys = [h[:n//512] for _,n,h in trace]
    require(all(len(h)==n//512 for h,(_,n,_) in zip(keys,trace,strict=True)), 'missing full blocks')
    return spec,offset,parent,owners,keys


def reconstruct(depth,method,parent,owners,blocks,ends,ordered=False):
    require(sorted(x['id'] for x in ends)==list(range(len(parent))) and all(
            a['finish_ns']<=b['finish_ns'] for a,b in zip(ends,ends[1:])), 'bad events')
    states = {r:OrderedDict() for r in range(128,256)}
    def touch(dst,tags):
        state = states[dst]
        for key in tags:
            state[key] = None
            state.move_to_end(key)
            if len(state)>depth:
                state.popitem(last=False)

    def suffix(size,tags,state):
        for key in tags:
            if size<=BLOCK or key not in state:
                break
            size -= BLOCK
        return size

    for dst,tags in zip(owners,blocks[:len(owners)],strict=True):
        touch(dst,tags)
    initial = {r:set(table) for r,table in states.items()}
    tail = blocks[len(owners):]
    j = changed = extra = ties = floor = 0
    selected = []
    for f,tags,x in zip(parent,tail,sorted(ends,key=lambda x:x['id']),strict=True):
        if not ordered and x['launch_ns']!=f.start_ns:
            require(not any(y['finish_ns']==x['launch_ns'] for y in ends),'ambiguous callback ordering')
        while j<len(ends) and ends[j]['finish_ns']<x['launch_ns']:
            old = ends[j]
            touch(old['dst'],tail[old['id']])
            j+=1
        opts = tuple(replace(a,size=suffix(f.size,tags,states[a.dst])) for a in f.offers)
        full = replace(f,dst=opts[0].dst,size=opts[0].size,offers=opts)
        low = restrict(full)
        allowed = full if method in UNRESTRICTED else low
        require((x['src'],x['ready_ns'])==(f.src,f.start_ns)
                and (x['dst'],x['bytes']) in {(a.dst,a.size) for a in allowed.offers},'invalid offer')
        changed += any(a.size!=suffix(f.size,tags,initial[a.dst]) for a in opts)
        extra += x['bytes']>low.size
        ties += len(low.offers)>1
        floor += low.size
        selected.append(allowed)
    return selected,dict(changed=changed,excess=extra,ties=ties,min_bytes=floor)


def load_or_run(w,cache,spec,parent,seed,policy,reuse,exe=EXE):
    fab = spec.fabric()
    args = [policy,*map(str,[fab.leaves,fab.per_leaf,fab.spines,seed,1,0,spec.lag_ns,spec.service_ns])]
    files = {'traffic.txt':render(fab,parent),'topo.txt':fab.topology(),'cache.txt':cache}
    receipt = w/'online.json'
    tracked = [*files,'SimAI.conf','flows.csv','fct.txt','pfc.txt','schedule_ns.txt']
    if exe==TARGET:
        tracked.append('event_order.txt')
    def hashes():
        return dict(binary=sha(exe),args=args,files={name:sha(w/name) for name in tracked})
    if receipt.exists():
        require(json.loads(receipt.read_text())==hashes() and all((w/f).read_text()==value
                for f,value in files.items()),'modified online cache')
    else:
        require(not reuse,'raw files not found')
        w.mkdir(parents=True,exist_ok=True)
        for f,value in files.items():
            (w/f).write_text(value)
        make_config(w,cc=spec.cc,mtu=spec.mtu)
        with (w/'console.log').open('wb') as log:
            subprocess.run([str(exe),*args],cwd=w,check=True,timeout=1200,stdout=log,stderr=log,
                           env={**os.environ,'AS_SEND_LAT':'0','AS_NVLS_ENABLE':'0'})
        receipt.write_text(json.dumps(hashes(),sort_keys=True))
    with (w/'flows.csv').open() as f:
        return [{k:int(v) for k,v in row.items()} for row in csv.DictReader(f)]


def location(scene,shape,seed,method):
    return RAW/f'{scene}-{shape}-{seed}-{method}'


def check_order(ends,order):
    seq = sorted(ends,key=lambda r:r['id'])
    require([i-1 for i in order if i>0]==list(range(len(ends))) and
            [-i-1 for i in order if i<0]==[q['id'] for q in ends] and
            len(order)==2*len(ends),'unexpected callback stream')
    times = [(seq[abs(i)-1]['launch_ns' if i>0 else 'finish_ns'],i<0) for i in order]
    require(times==sorted(times),'other same-time callback order')


def trial(scene,shape,seed,method,reuse=False):
    spec,offset,parent,owners,keys = inputs(scene,shape,seed)
    w = location(scene,shape,seed,method)
    policy = POLICY[method]
    cache = sidecar(spec.cache_blocks,method,owners,keys)
    ends = load_or_run(w,cache,spec,parent,seed,policy,reuse)
    if spec.service_ns and {x['launch_ns'] for x in ends}&{x['finish_ns'] for x in ends}:
        probe = w/'ordering'
        actual = load_or_run(probe,cache,spec,parent,seed,policy,reuse,exe=TARGET)
        require(ends==actual and sha(w/'fct.txt')==sha(probe/'fct.txt'),'order probe diverged')
        check_order(ends,list(map(int,(probe/'event_order.txt').read_text().split())))
    flows,metrics = reconstruct(spec.cache_blocks,method,parent,owners,keys,ends,ordered=True)
    stock = w/'reference'
    require(not reuse or (stock/'manifest.json').is_file(),'reference missing')
    r = run_one(stock,spec,seed,policy,CACHE_BINARY,True,flows)
    # Online state and delayed counters are independently inspected rather than
    # the legacy cache check, which assumes no lag and allows only NetKV.
    audit = check_run(stock,{k:v for k,v in r.items() if k!='cache_blocks'},paths=True)
    for name in ('flows.csv','fct.txt','pfc.txt','topo.txt','SimAI.conf'):
        require(sha(w/name)==sha(stock/name),'online and independent replay diverged')
    return dict(scene=scene,shape=shape,seed=seed,method=method,offset=offset,
                parent_sha=sha(w/'traffic.txt'),cache_sha=sha(w/'cache.txt'),input_sha=r['input_sha'],
                flow_sha=sha(w/'flows.csv'),qp_sha=sha(w/'fct.txt'),binary=sha(EXE),
                reference=audit['executable'],checked=audit['observed'],pfc=r['pfc_pause'],
                uncached=sum(f.size for f in parent),**metrics,bytes=r['bytes'],
                mean_us=r['mean_us'],p95_us=r['p95_us'],p99_us=r['p99_us'])


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--service',action='store_true')
    arg = p.parse_args()
    parallel(EXTRA_ITEMS if arg.service else ITEMS,trial,arg.workers,
             RAW/('service.csv' if arg.service else 'runlist.csv'))
