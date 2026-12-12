"""SimAI replay of a single, synchronized MoE inter-server dispatch."""
from __future__ import annotations
from collections import Counter
from dataclasses import dataclass
from itertools import product
from functools import lru_cache
import argparse
import json
import numpy as np
from .lab import Fabric,Flow,ROOT
from .study import rng,parallel,execute,digest,sha
from .evaluate import check_run
from .diagnostics import read

PILOT=('ecmp','count','rail','greedy','equal','avoid','min','quota','min-lane','quota-lane')
POLICIES=PILOT+('paired','paired-split','avoid-lane')


@dataclass(frozen=True)
class Scenario:
    hosts:int
    shape:str
    tokens:int
    low:int

    def __post_init__(self):
        if self.hosts%8 or not 16<=self.hosts<=1024 or self.shape not in ('flat','moe','hot'):
            raise ValueError('invalid dispatch')
        if self.tokens<1 or self.low not in (25,50,100):
            raise ValueError('bad parameters')

    @property
    def leaves(self):return self.hosts//8

    def fabric(self):
        links=tuple((r,r%4) for r in range(self.leaves)) if self.low!=100 else ()
        return Fabric(self.leaves,8,4,slow_links=links,reduced=self.low)


@lru_cache(maxsize=16)
def _traffic(n,shape,tokens,seed):
    leaves=n//8
    gen=rng(seed,5301)
    weight=np.ones(n)
    if shape=='hot':
        hot=int(rng(seed,5302).integers(leaves))
        weight[8*hot:8*(hot+1)]=1.6
    result=[]
    for sender in range(n):
        if shape=='flat':counts=[max(1,8*tokens//leaves)]*leaves
        else:
            # Exponential race without replacement. Expert IDs are physical positions.
            race=gen.exponential(size=(tokens,n))/weight
            top8=np.argpartition(race,7,axis=1)[:,:8]
            counts=np.bincount(top8.ravel()//8,minlength=leaves)
        for remote,q in enumerate(counts):
            if remote!=sender//8 and q:
                result.append((sender,8*remote+sender%8,int(q)*8192))
    rng(seed,5303).shuffle(result)
    return tuple(result)


def demands(s,seed):return _traffic(s.hosts,s.shape,s.tokens,seed)


@lru_cache(None)
def quota(k,a,b,slow,mode):
    if k<3 or not (0<=a<k and 0<=b<k and 0<slow<=1):
        raise ValueError('invalid trunk index or rate')
    mask={a,b}
    if mode=='equal' or slow==1:return (1/k,)*k
    if mode=='min':low=slow/(k-len(mask)+len(mask)*slow)
    elif mode=='quota':low=slow/(k-1+slow)
    elif mode=='avoid':low=0.
    else:raise ValueError(mode)
    high=(1-len(mask)*low)/(k-len(mask))
    return tuple(low if i in mask else high for i in range(k))


def lane_share(w,l,n):
    if not 0<=l<n:raise ValueError('lane index')
    edge=np.cumsum(w)*n
    overlap=np.diff(np.clip(np.r_[0.,edge]-l,0.,1.))
    overlap[overlap<1e-12]=0.
    return overlap


@lru_cache(None)
def _lane(w,l):return tuple(lane_share(w,l,8))


def split(n,w):
    x=[n*v for v in w]
    base=list(map(int,x))
    left=n-sum(base)
    if left<0 or left>len(w):raise ValueError('invalid proportions')
    for i in sorted(range(len(w)),key=lambda i:base[i]-x[i])[:left]:base[i]+=1
    return base


def _greedy(s,matrix):
    up,down=Counter(),Counter()
    plan={}
    for u,v,n in sorted(matrix,key=lambda t:-t[2]):
        a,b=u//8,v//8
        def key(p):
            x=(up[a,p]+n)/(s.low if a%4==p else 100)
            y=(down[b,p]+n)/(s.low if b%4==p else 100)
            return max(x,y),x+y,(p-u-a-b)%4
        p=min(range(4),key=key)
        up[a,p]+=n
        down[b,p]+=n
        plan[u,v]=p
    return plan


@lru_cache(None)
def _paired(leaves,low,a,b,lane):
    """Static assignment for a balanced population of four degradation classes."""
    if low==100:return lane%4
    if leaves<8 or leaves%4:raise ValueError('unbalanced classes')
    fast=tuple(p for p in range(4) if p not in (a%4,b%4))
    if len(fast)==2:return fast[lane%2]
    same=leaves//4-1
    budget=8*(leaves-1)*low//(300+low)
    # Each intra-class offset occurs once at every source and destination.
    offset=((b-a)%leaves)//4-1
    before=offset*budget//same
    count=(offset+1)*budget//same-before
    if (lane+offset)%8<count:return a%4
    return fast[(8*offset-before+(lane+offset)%8-count)%3]


def route(s,matrix,policy):
    if policy not in POLICIES:raise ValueError(policy)
    if policy=='greedy':plan=_greedy(s,matrix)
    flows=[]
    for u,v,n in matrix:
        a,b=u//8,v//8
        lane=(u%8+a+b)%8
        if policy in ('ecmp','count'):flows.append(Flow(0,u,v,n))
        elif policy=='rail':flows.append(Flow(0,u,v,n,lane%4))
        elif policy=='greedy':flows.append(Flow(0,u,v,n,plan[u,v]))
        elif policy=='paired':
            flows.append(Flow(0,u,v,n,_paired(s.leaves,s.low,a,b,lane)))
        else:
            mode=policy.removesuffix('-lane')
            if mode=='paired-split' and s.low<100:
                if s.leaves<8 or s.leaves%4:raise ValueError('unbalanced classes')
                q=(s.leaves-1)*s.low/((s.leaves//4-1)*(300+s.low))
                if a%4==b%4:w=tuple(q if p==a%4 else (1-q)/3 for p in range(4))
                else:w=quota(4,a%4,b%4,s.low/100,'avoid')
            else:w=quota(4,a%4,b%4,s.low/100,mode)
            if policy.endswith('-lane'):w=_lane(w,lane)
            flows.extend(Flow(0,u,v,q,p) for p,q in enumerate(split(n,w)) if q)
    return flows


def verify_plan(s,matrix,flows,policy):
    logical={(u,v):n for u,v,n in matrix}
    if len(logical)!=len(matrix):raise ValueError('duplicate message')
    seen=set()
    totals=Counter()
    fixed=policy not in ('ecmp','count')
    for f in flows:
        item=f.src,f.dst,f.path
        if (f.start_ns or f.size<=0 or item in seen or not -1<=f.path<4 or
                fixed!=(f.path>=0) or f.src//8==f.dst//8 or f.dst>=s.hosts):
            raise ValueError('invalid QP')
        seen.add(item)
        totals[f.src,f.dst]+=f.size
    if totals!=logical:raise ValueError('changed logical demands')


def run_cell(work,s,seed,policy,buffer_mib=32):
    matrix=demands(s,seed)
    flows=route(s,matrix,policy)
    verify_plan(s,matrix,flows,policy)
    backend=policy if policy in ('ecmp','count') else 'fixed'
    extra={} if buffer_mib==32 else dict(buffer_mib=buffer_mib)
    m=execute(work,s.fabric(),flows,backend,seed,audit=True,**extra)
    if f'BUFFER_SIZE {buffer_mib}' not in (work/'SimAI.conf').read_text().splitlines():
        raise ValueError('wrong switch buffer')
    audit=check_run(work,dict(policy=backend,seed=seed,**m),paths=True)
    rows=read(work)
    if len(rows)!=audit['observed']:raise ValueError('unaudited path')
    end=Counter()
    tx,rx,src,dst,up,down=(Counter() for _ in range(6))
    for f,r in zip(flows,rows):
        p=r['observed']
        if f.path>=0 and f.path!=p:raise ValueError('wrong path')
        u,v,n=f.src,f.dst,f.size
        tx[u]+=n
        rx[v]+=n
        src[u//8]+=n
        dst[v//8]+=n
        up[u//8,p]+=n
        down[v//8,p]+=n
        end[u,v]=max(end[u,v],r['finish_ns'])
    access=max(max(tx.values()),max(rx.values()))/100
    aggregate=max(max(src.values()),max(dst.values()))/(300+s.low)
    worst=max(n/(s.low if p==a%4 else 100) for trunk in (up,down) for (a,p),n in trunk.items())
    ideal=max(access,aggregate)*.008
    bound=max(access,worst)*.008
    times=np.asarray(list(end.values()))/1e3
    if len(end)!=len(matrix) or times.max()<bound-1e-6 or bound<ideal-1e-6:
        raise ValueError('serialization bound or message discrepancy')
    return dict(hosts=s.hosts,shape=s.shape,tokens=s.tokens,low=s.low,seed=seed,policy=policy,
                logical=len(matrix),bytes=m['bytes'],qp_count=m['n'],checked=audit['observed'],
                cct_us=float(times.max()),mean_us=float(times.mean()),
                p95_message_us=float(np.quantile(times,.95)),ideal_us=ideal,planned_bound_us=bound,
                rx_skew=max(rx.values())*s.hosts/m['bytes'],pfc_pause=m['pfc_pause'],
                logical_sha=digest(json.dumps(matrix)),input_sha=m['input_sha'],
                qp_sha=sha(work/'fct.txt'),executable=audit['executable'],buffer_mib=buffer_mib,
                drops=(work/'console.log').read_text().count('Drop: queue:'))


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--tag',default='dev',choices=['dev','test','scale','stress','validate','large'])
    p.add_argument('--hosts',type=int,nargs='+',default=[64])
    p.add_argument('--shapes',nargs='+',default=['moe','flat'])
    p.add_argument('--tokens',type=int,default=64)
    p.add_argument('--buffer',type=int,default=32)
    p.add_argument('--lows',type=int,nargs='+',default=[25,100])
    p.add_argument('--seeds',type=int,nargs='+',default=[5511,5512,5513])
    p.add_argument('--policies',nargs='+',choices=POLICIES,default=PILOT)
    p.add_argument('--workers',type=int,default=2)
    a=p.parse_args()
    items=list(product(a.hosts,a.shapes,a.lows,a.seeds,a.policies))
    if len(items)!=len(set(items)):raise ValueError('repeated run')
    def one(h,shape,rate,seed,policy):
        s=Scenario(h,shape,a.tokens,rate)
        work=ROOT/'runs/exchange'/f'h{h}-{shape}-t{a.tokens}-r{rate}-s{seed}-{policy}'
        if a.buffer!=32:work=work.with_name(f'b{a.buffer}-'+work.name)
        return run_cell(work,s,seed,policy,a.buffer)
    parallel(items,one,a.workers,ROOT/'results/diversity'/f'exchange_{a.tag}.csv')


if __name__=='__main__':main()
