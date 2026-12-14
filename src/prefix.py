"""Window-paired minimum-byte controls with frozen decoder caches."""
from dataclasses import replace
from itertools import product
from argparse import ArgumentParser

from .lab import ROOT, render
from .real import CacheSpec, records, replay, task, CACHE_BINARY
from .fabric import run_one
from .cache_ties import restrict
from .trace_audit import prefix_counts
from .study import digest, parallel, sha
from .evaluate import check_run
from .diagnostics import read

OUT = ROOT/'studies/prefix/runs.csv'
POLICIES = dict(first='netkv+social', rack='rack+social', count='joint+count',
                tied='joint+social', cap='joint+social', free='joint+social')
SHAPES = ('conversation','toolagent')
ITEMS = list(product(SHAPES,(32,128),range(6),POLICIES))
HISTORY = 1500
N = 256
BLOCK = 512*1024


def interval(rows, i):
    start = 4500 + 1200*i
    while rows[start-1][0] == rows[start][0]:
        start += 1
    if start+N > min(len(rows),4500+1200*(i+1)):
        raise ValueError('overlapping or incomplete observation')
    return start, rows[start-HISTORY:start+N]


def capped(f):
    """Limit per-request excess both absolutely and relative to minimum bytes."""
    floor = restrict(f).size
    limit = floor + min(BLOCK, floor//10)
    choices = tuple(a for a in f.offers if a.size <= limit)
    return replace(f,offers=choices,dst=choices[0].dst,size=choices[0].size)


def simulate(shape,blocks,i,method):
    seed = 13001+i
    offset, trace = interval(records(shape),i)
    spec = CacheSpec(shape=shape,cache_blocks=blocks,offset=HISTORY,n=N,choices=4,scale=128)
    parent,meta = replay(spec,seed,trace)
    stats = prefix_counts(spec,seed,trace,parent)
    if any(meta[k]!=stats[k] for k in ('min_bytes','uncached_bytes')) or stats['different']!=meta['differing']:
        raise ValueError('reverse LRU check')
    mins = list(map(restrict,parent))
    caps = list(map(capped,parent))
    policy = POLICIES[method]
    work = ROOT/'runs/prefix'/f'{shape}-{blocks}-{seed}-{method}'
    subset = parent if method in ('first','free') else caps if method=='cap' else mins
    if method=='first':
        r = task(work,spec,seed,policy,rows=trace)
    else:
        r = run_one(work,spec,seed,policy,CACHE_BINARY,True,subset)
        r.update(netkv_active_max=0,cap_hits=0,cap_changes=0)
    audits = check_run(work,r,paths=True)
    selected = read(work)
    if audits['observed']!=N or r['input_sha']!=digest(render(spec.fabric(),subset)):
        raise ValueError('missing or incorrect inputs or paths')
    excess = 0
    for x,f,m,c in zip(selected,parent,mins,caps,strict=True):
        b = x['bytes']
        if (x['ready_ns'],x['src'])!=(f.start_ns,f.src) or b<m.size:
            raise ValueError('arrival or byte mismatch')
        if method=='cap' and b-m.size>min(BLOCK,m.size//10):
            raise ValueError('budget exceeded')
        if method not in ('cap','free') and b!=m.size:
            raise ValueError('minimum violated')
        excess += b>m.size
    return dict(shape=shape,blocks=blocks,seed=seed,offset=offset,method=method,
                policy=policy,n=N,**meta,tied=stats['min_tied'],no_hit=stats['no_hit'],
                relaxed=sum(len(c.offers)>len(m.offers) for c,m in zip(caps,mins)),
                excess=excess,bytes=r['bytes'],mean_us=r['mean_us'],p95_us=r['p95_us'],
                p99_us=r['p99_us'],pfc=r['pfc_pause'],checked=audits['observed'],
                parent_sha=digest(render(spec.fabric(),parent)),input_sha=r['input_sha'],
                qp_sha=sha(work/'fct.txt'),binary=audits['executable'])


if __name__=='__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('--workers',type=int,default=3)
    parallel(ITEMS,simulate,p.parse_args().workers,OUT)
