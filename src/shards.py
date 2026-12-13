"""Stronger within-class controls and 8-port racks for heterogeneous AllReduce."""
from collections import defaultdict
from dataclasses import replace
from itertools import product
import argparse
import random

from .lab import Flow,ROOT
from .portfolios import OUT,topology,layouts,rates_for,wire_cost,allocation
from .study import execute,parallel,sha,digest
from .evaluate import check_run
from .diagnostics import read
from .hetero import audit_rows

BASE=ROOT/'runs/shards'
SIZE=4*1024**2
RULE='fast_dense'


def net_for(leaves,width,count,seed):
    if width not in (4,8):raise ValueError('unsupported rack width')
    return replace(topology(leaves*4,count,25,seed),per_leaf=width)


def choose(fab,seed,mode):
    width=fab.per_leaf
    orders=layouts(replace(fab,per_leaf=4),seed)
    base=orders[mode if mode in ('plain','kitor') else 'best']
    shared=[base]*width
    plans=[shared]
    slow=dict(fab.slow_links)
    bins=defaultdict(list)
    for i,x in enumerate(base):
        bins[slow.get(x)].append(i)
    if mode in ('one','eight','auto','unit'):
        rng=random.Random(seed+54401)
        for attempt in range(8 if mode=='eight' else 1):
            candidate=[base]
            for j in range(1,width):
                lane=base.copy()
                for positions in bins.values():
                    source=positions.copy()
                    if mode in ('auto','unit'):
                        offset=j*len(source)//width if mode=='auto' else j%len(source)
                        source=source[offset:]+source[:offset]
                    else:rng.shuffle(source)
                    for i,k in zip(positions,source):lane[i]=base[k]
                candidate.append(lane)
            plans.append(candidate)
    elif mode=='oracle':
        from .layout_oracle import load_orders
        plans.append(load_orders(fab,seed))
    elif mode not in ('plain','kitor','best'):
        raise ValueError('unknown mapping')
    for plan in plans:
        if (plan[0]!=base or len(plan)!=width
            or any(sorted(o)!=sorted(base) or
                   any(slow.get(a)!=slow.get(b) for a,b in zip(o,base)) for o in plan)):
            raise ValueError('changed assignment class')
    scores=[wire_cost(fab,order,RULE) for order in plans]
    return plans[scores.index(min(scores))],scores


def compile_orders(fab,size,orders):
    n,width=fab.hosts,fab.per_leaf
    depth=n.bit_length()-1
    if (size<=0 or size%(4*n) or n!=1<<depth or len(orders)!=width
        or any(sorted(row)!=list(range(fab.leaves)) for row in orders)):
        raise ValueError('invalid schedule')
    pos=[{r:i for i,r in enumerate(row)} for row in orders]
    slow=dict(fab.slow_links)
    flows=[]
    for t in range(2*depth):
        level=min(t,2*depth-1-t)
        amount=size>>(level+1)
        for src in range(n):
            a,j=divmod(src,width)
            if (1<<level)<width:
                flows.append(Flow(0,src,src^(1<<level),amount,j%4,job=0,step=t))
            else:
                b=orders[j][pos[j][a]^((1<<level)//width)]
                rates=rates_for(fab,a,b,slow)
                for p,v in allocation(amount,rates,RULE)[0]:
                    flows.append(Flow(0,src,b*width+j,v,p,job=0,step=t))
    return flows


def certify(flows,fab,size):
    """Infer coordinates from transmitted QPs and check exact per-element contributors."""
    width,n=fab.per_leaf,fab.hosts
    depth=n.bit_length()-1
    local=width.bit_length()-1
    if not (depth>local and n==2**depth and width in (4,8) and size>0 and size%(4*n)==0):
        raise ValueError('bad dimensions')
    stages=[{} for _ in range(depth*2)]
    for f in flows:
        if (not 0<=f.step<len(stages) or not 0<=f.src<n or not 0<=f.dst<n or f.src==f.dst
            or f.job!=0 or f.start_ns or f.gap_ns or f.offers or not 0<=f.path<4
            or f.size<=0 or f.size%4):
            raise ValueError('invalid QP')
        group=stages[f.step].setdefault(f.src,[])
        if group and (group[0].dst!=f.dst or any(q.path==f.path for q in group)):
            raise ValueError('split across peers or duplicate path')
        group.append(f)
    if any(len(stage)!=n for stage in stages):raise ValueError('missing sender')
    peers=[[stage[i][0].dst for i in range(n)] for stage in stages]
    coord={i:i for i in range(width)}
    for t in range(local,depth):
        for i,x in list(coord.items()):
            j=peers[t][i]
            if j in coord or i%width!=j%width:raise ValueError('invalid independent lanes')
            coord[j]=x|(1<<t)
    state=[(0,size,1<<i) for i in range(n)]
    complete=(1<<n)-1
    for t,senders in enumerate(stages):
        b=min(t,2*depth-1-t)
        after=[]
        for i,j in enumerate(peers[t]):
            if (peers[t][j]!=i or peers[-1-t][i]!=j or (b>=local and coord[i]^coord[j]!=(1<<b))
                or (b<local and (j!=i^(1<<b) or len(senders[i])!=1))
                or (b>=local and j%width!=i%width)
                or sum(x.size for x in senders[i])!=size>>(b+1)):
                raise ValueError('volume, symmetry or order mismatch')
            lo,hi,mine=state[i]
            x,y,other=state[j]
            if t<depth:
                if (lo,hi)!=(x,y) or mine&other:raise ValueError('non-disjoint reduction')
                if coord[i]&(1<<t):lo=(lo+hi)//2
                else:hi=(lo+hi)//2
                after.append((lo,hi,mine|other))
            else:
                if mine!=complete or other!=complete or not (hi==x or y==lo):
                    raise ValueError('incomplete or noncontiguous gather')
                after.append((min(lo,x),max(hi,y),complete))
        state=after
    if state!=[(0,size,complete)]*n:raise ValueError('incomplete output')


def design(tag):
    if tag=='control':
        return list(product([32],[4],[32],range(8601,8617),['best','auto','one','eight']))
    if tag=='oracle':
        return list(product([32],[4],[32],range(8601,8617),['oracle']))
    if tag not in ('width','large'):raise ValueError('unknown tag')
    l,seeds=(32,range(8701,8709)) if tag=='width' else (128,range(8801,8805))
    return list(product([l],[8],[l//2,l],seeds,['plain','kitor','best','auto','eight']))


def evaluate(leaves,width,count,seed,mode,*,raw=False):
    fab=net_for(leaves,width,count,seed)
    order,scores=choose(fab,seed,mode)
    flows=compile_orders(fab,SIZE,order)
    certify(flows,fab,SIZE)
    work=BASE/f'l{leaves}-w{width}-c{count}-s{seed}-{mode}'
    if raw and not (work/'manifest.json').exists():raise ValueError('expected existing run')
    m=execute(work,fab,flows,'fixed',seed,audit=True)
    receipt=check_run(work,dict(policy='fixed',seed=seed,**m),paths=True)
    rounds=audit_rows(fab,flows,read(work))
    if (sum(r['slow_bytes'] for r in rounds) or m['bytes']!=2*(fab.hosts-1)*SIZE
        or sum(r['cross_bytes'] for r in rounds)!=2*(leaves-1)*SIZE
        or receipt['observed']!=sum(1 for f in flows if f.src//width!=f.dst//width)
        or rounds[-1]['end_ns']!=round(m['span_us']*1000)):
        raise ValueError('byte, path or timing mismatch')
    return dict(leaves=leaves,width=width,count=count,seed=seed,mapping=mode,rule=RULE,
                ranks=fab.hosts,payload=SIZE,topology_sha=digest(fab.topology()),
                candidates=len(scores),distinct=len(set(scores)),switched=int(min(scores)<scores[0]),
                base_cost=scores[0],cost=min(scores),qps=len(flows),checked=receipt['observed'],
                bytes=m['bytes'],bound_us=sum(r['bound_ns'] for r in rounds)/1000,span_us=m['span_us'],
                pfc=m['pfc_pause'],input_sha=m['input_sha'],fct_sha=sha(work/'fct.txt'),
                binary=receipt['executable'])


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('tag',choices=('control','width','large','oracle'))
    p.add_argument('--workers',type=int,default=1)
    a=p.parse_args()
    parallel(design(a.tag),evaluate,a.workers,OUT/f'shards_{a.tag}.csv')
