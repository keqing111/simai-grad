"""Change only synchronization scope in fixed AllReduce schedules."""
from __future__ import annotations
import argparse
from collections import defaultdict
from functools import lru_cache
import json
from itertools import product
import pandas as pd
from . import shards
from .design import project_usage,PROJECT_QUOTA_BYTES
from .diagnostics import read
from .evaluate import check_run
from .lab import ROOT,render
from .portfolios import BASE as PORTFOLIOS,OUT
from .shards import RULE,SIZE
from .study import execute,parallel,digest,sha

BINARY=ROOT/'bin/SimAIPair'
BASE=ROOT/'runs/pair'
TABLE=OUT/'pair.csv'
GROUPS={
    'confirm':(32,4,(4,16,24,32),range(8301,8313),('plain','kitor','best','auto')),
    'control':(32,4,(32,),range(8601,8617),('best','auto','eight')),
    'large':(128,8,(64,128),range(8801,8805),('plain','kitor','best','auto','eight')),
}
KEYS=['suite','count','seed','mapping','scope']


def design():
    tests=[(tag,max(c),seeds[0],'auto','global') for tag,(_,_,c,seeds,_) in GROUPS.items()]
    return tests+[(tag,k,s,m,'pair') for tag,(_,_,c,seeds,modes) in GROUPS.items()
                  for s,k,m in product(seeds,c,modes)]


def reference_path(tag,k,s,m):
    if tag=='confirm':
        return PORTFOLIOS/f'n128-m{SIZE}-c{k}-r25-s{s}-{m}-{RULE}-o0'
    leaves,w=GROUPS[tag][:2]
    return shards.BASE/f'l{leaves}-w{w}-c{k}-s{s}-{m}'


@lru_cache(None)
def references():
    originals={}
    for tag,(l,w,cs,seeds,modes) in GROUPS.items():
        df=pd.read_csv(OUT/('portfolio_confirm.csv' if tag=='confirm' else f'shards_{tag}.csv'))
        rows=df[(df.rule==RULE)&df.mapping.isin(modes)]
        if len(rows)!=len(cs)*len(seeds)*len(modes):raise ValueError('incomplete references')
        for row in rows.itertuples():
            key=tag,row.count,row.seed,row.mapping
            if (key in originals or row.count not in cs or row.seed not in seeds
                or row.ranks!=l*w or row.payload!=SIZE):raise ValueError('wrong reference')
            originals[key]=row
    return originals


def inspect(fab,flows,rows,local):
    """Check the event clock independently. Also replay fixed pair service times in a DAG."""
    n,w=fab.hosts,fab.per_leaf
    steps=2*(n.bit_length()-1)
    edges=[defaultdict(list) for _ in range(steps)]
    if len(rows)!=len(flows):raise ValueError('missing QP')
    slow=dict(fab.slow_links)
    for i,(f,r) in enumerate(zip(flows,rows)):
        a,b=f.src//w,f.dst//w
        route=-1 if a==b else f.path
        if ((r['id'],r['job'],r['step'],r['src'],r['dst'],r['bytes'],r['path'],r['observed'])!=
                (i,0,f.step,f.src,f.dst,f.size,route,route) or
                (a!=b and (route in (slow.get(a),slow.get(b)) or r['packets']<(f.size+8999)//9000))):
            raise ValueError('incorrect route or QP')
        u,v=sorted((f.src,f.dst))
        edges[f.step][u,v].append(r)
    last=path=[0]*n
    early=early_bytes=0
    for t,stage in enumerate(edges):
        finish=[0]*n
        estimate=[0]*n
        gate=max(last)
        for (u,v),part in stage.items():
            if (u==v or finish[u] or finish[v] or {r['src'] for r in part}!={u,v}):
                raise ValueError('incorrect or incomplete exchange')
            start=max(last[u],last[v]) if local else gate
            if any(not start==r['ready_ns']==r['launch_ns']<r['finish_ns'] for r in part):
                raise ValueError('incorrect release time')
            if start<gate:
                early+=1
                early_bytes+=sum(r['bytes'] for r in part)
            end=max(r['finish_ns'] for r in part)
            finish[u]=finish[v]=end
            estimate[u]=estimate[v]=max(path[u],path[v])+end-start
        if not all(finish) or (local and estimate!=finish) or max(estimate)>max(finish):
            raise ValueError('inconsistent step or critical path')
        last,path=finish,estimate
    return dict(span_ns=max(last),critical_ns=max(path),early=early,early_bytes=early_bytes)


def common_prefix(a,b):
    if len(a)!=len(b):raise ValueError('mismatched QPs')
    changed=[min(x['ready_ns'],y['ready_ns']) for x,y in zip(a,b) if x['ready_ns']!=y['ready_ns']]
    limit=min(changed) if changed else max(r['finish_ns'] for r in a)+1
    first=[r for r in a if r['finish_ns']<limit]
    if first!=[r for r in b if r['finish_ns']<limit]:
        raise ValueError('different QP history before first release change')
    return len(first)


def sample(tag,k,s,m,scope,*,raw=False):
    ref=references()[tag,k,s,m]
    l,w=GROUPS[tag][:2]
    fab=shards.net_for(l,w,k,s)
    flows=shards.compile_orders(fab,SIZE,shards.choose(fab,s,m)[0])
    shards.certify(flows,fab,SIZE)
    if digest(render(fab,flows))!=ref.input_sha or digest(fab.topology())!=ref.topology_sha:
        raise ValueError('paired schedule differs from global')
    old=reference_path(tag,k,s,m)
    new=BASE/scope/old.name
    if not (old/'manifest.json').is_file() or raw and not (new/'manifest.json').is_file():
        raise ValueError('missing raw files')
    previous=json.loads((old/'manifest.json').read_text())
    meta=previous['parameters']
    if (meta['options']!={'audit':True} or meta['policy']!='fixed' or meta['seed']!=s or
        meta['stream']!=ref.input_sha or meta['topology']!=ref.topology_sha or
        previous['executable_sha']!=ref.binary or sha(old/'fct.txt')!=ref.fct_sha):
        raise ValueError('bad reference')
    check_run(old,dict(seed=s,policy='fixed',**previous['summary']),paths=True)
    a=read(old)
    before=inspect(fab,flows,a,False)
    local=scope=='pair'
    stats=execute(new,fab,flows,'fixed',s,binary=BINARY,extra=[int(local)],audit=True)
    audit=check_run(new,dict(seed=s,policy='fixed',**stats),paths=True)
    b=read(new)
    after=inspect(fab,flows,b,local)
    prefix=common_prefix(a,b)
    files=['traffic.txt','topo.txt','SimAI.conf']
    if not local:files+=['flows.csv','fct.txt','pfc.txt']
    if (any(sha(old/f)!=sha(new/f) for f in files) or any(x['port']!=y['port'] for x,y in zip(a,b))
        or stats['n']!=ref.qps or stats['bytes']!=ref.bytes or audit['observed']!=ref.checked
        or before['span_ns']!=round(ref.span_us*1000) or after['span_ns']!=round(stats['span_us']*1000)):
        raise ValueError('unmatched runs')
    return dict(suite=tag,count=k,seed=s,mapping=m,scope=scope,ranks=fab.hosts,width=w,
                global_ns=before['span_ns'],fixed_ns=before['critical_ns'],**after,
                qps=ref.qps,checked=ref.checked,bytes=ref.bytes,pfc=stats['pfc_pause'],
                prefix=prefix,input_sha=ref.input_sha,topology_sha=ref.topology_sha,
                clock_sha=sha(new/'flows.csv'),
                ports_sha=digest(''.join(str(r['port'])+'\\n' for r in b)),
                global_fct_sha=ref.fct_sha,fct_sha=sha(new/'fct.txt'),binary=audit['executable'])


def run(workers):
    tasks=design()
    totals=sum(references()[key[:4]].qps for key in tasks)
    used=project_usage()
    if used+totals*1024+len(tasks)*131072>PROJECT_QUOTA_BYTES or not 1<=workers<=7:
        raise ValueError('check space and worker count')
    # Control replays are a hard precondition for starting the paired tests.
    for case in tasks[:3]:
        print('global control',case,sample(*case)['span_ns'],flush=True)
    parallel(tasks,sample,workers,TABLE)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=int,default=2)
    args=parser.parse_args()
    run(args.workers)
