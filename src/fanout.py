"""Block-level model dissemination. All timings come from SimAI QpComplete."""
from __future__ import annotations
import argparse
from collections import Counter
from itertools import product
from .lab import Fabric,Flow,ROOT
from .study import parallel,execute,sha
from .diagnostics import read
from .evaluate import check_run
import numpy as np


def cube(n,chunks):
    """Ganesan-Seshadri power-of-two binomial pipeline as described by RDMC."""
    if n<1 or n&(n-1) or chunks<1:raise ValueError('non-power of two or no blocks')
    if n==1:return []
    d=n.bit_length()-1
    highest=[-1]*n
    steps=[]
    for t in range(chunks+d-1):
        highest[0]=min(t,chunks-1)
        peers=[(i,i^(1<<(t%d)),b) for i,b in enumerate(highest) if b>=0]
        steps.append([(i,j,b) for i,j,b in peers if j])
        for _,j,b in steps[-1]:highest[j]=max(highest[j],b)
    return steps


def plan(fab,total,chunks,width):
    """Replace a virtual cube participant by a short full-duplex physical chain."""
    if (not 1<=chunks<=total or width<=0 or fab.hosts%width or width&(width-1)
            or (width!=fab.hosts and fab.per_leaf%width)):
        raise ValueError('invalid block or chain size')
    flows=[]
    def add(u,v,b):
        size=total//chunks+int(b<total%chunks)
        path=(u//width)%fab.spines if u//fab.per_leaf!=v//fab.per_leaf else -1
        flows.append(Flow(0,u,v,size,path,b,len(flows)+1))
    def local(g,b):
        for i in range(g*width,(g+1)*width-1):add(i,i+1,b)
    for b in range(chunks):local(0,b)
    for exchanges in cube(fab.hosts//width,chunks):
        for g,h,b in exchanges:
            add((g+1)*width-1,h*width,b)
            local(h,b)
    return flows


def predecessors(fab,flows,depth):
    """Independent verification of payload existence and per-NIC FIFO slots."""
    if not 1<=depth<=64 or not flows:raise ValueError('bad credit depth')
    copies={}
    sizes={}
    events=[[] for _ in range(2*fab.hosts)]
    parents=[]
    for i,f in enumerate(flows):
        a,b,c=f.src,f.dst,f.job
        if (f.step!=i+1 or f.start_ns or f.gap_ns or c<0 or b==0 or
                (b,c) in copies or sizes.setdefault(c,f.size)!=f.size):
            raise ValueError('bad edge')
        if a and (a,c) not in copies:raise ValueError('forwarded before reception')
        need={copies[a,c]} if a else set()
        for ledger in (events[a],events[fab.hosts+b]):
            if len(ledger)>=depth:need.add(ledger[-depth])
            ledger.append(i)
        parents.append(need)
        copies[b,c]=i
    if len(copies)!=len(sizes)*(fab.hosts-1) or sorted(sizes)!=list(range(len(sizes))):
        raise ValueError('incomplete dissemination')
    return parents


def trial(work,fab,total,chunks,width,depth,policy,seed):
    flows=plan(fab,total,chunks,width)
    prior=predecessors(fab,flows,depth)
    if sum(f.size for f in flows)!=(fab.hosts-1)*total:raise ValueError('changed payload')
    if policy!='fixed':
        from dataclasses import replace
        flows=[replace(f,path=-1) for f in flows]
    m=execute(work,fab,flows,policy,seed,binary=ROOT/'bin/SimAIFanout',audit=True,extra=[depth])
    audit=check_run(work,dict(policy=policy,seed=seed,**m),paths=True)
    rows=read(work)
    complete,base,cross,tx,wire=(Counter() for _ in range(5))
    for i,r in enumerate(rows):
        ready=max((rows[p]['finish_ns'] for p in prior[i]),default=0)
        if r['ready_ns']!=ready or r['launch_ns']!=ready:raise ValueError('DAG violation')
        f=flows[i]
        if f.size!=r['bytes'] or f.path>=0 and r['observed']!=f.path:
            raise ValueError('different QP or path')
        a,b=f.src//fab.per_leaf,f.dst//fab.per_leaf
        if a!=b:
            if r['observed']<0:raise ValueError('missing path')
            cross[a]+=f.size
            wire[a,r['observed']]+=f.size
        tx[f.src]+=f.size
        complete[f.dst]=max(complete[f.dst],r['finish_ns'])
        if f.job==0:base[f.dst]=r['finish_ns']
    if len(complete)!=fab.hosts-1 or len(base)!=fab.hosts-1:raise ValueError('missing recipient')
    ideal=max(max(tx.values())/fab.edge,total/fab.edge,max(wire.values(),default=0)/fab.trunk)*.008
    last=max(complete.values())/1e3
    if last+1e-6<ideal:raise ValueError('serialization bound')
    return dict(hosts=fab.hosts,spines=fab.spines,total=total,chunks=chunks,width=width,depth=depth,
                policy=policy,seed=seed,span_us=last,ideal_us=ideal,
                mean_us=float(np.mean(list(complete.values()))/1e3),
                p95_us=float(np.quantile(list(complete.values()),.95)/1e3),
                first_block_us=max(base.values())/1e3,qps=m['n'],bytes=m['bytes'],
                cross=audit['observed'],cross_bytes=sum(cross.values()),pfc_pause=m['pfc_pause'],
                input_sha=m['input_sha'],fct_sha=sha(work/'fct.txt'),binary=audit['executable'])


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--tag',default='pilot',choices=['pilot','paired','sweep','scale','control','verify'])
    p.add_argument('--hosts',type=int,nargs='+',default=[64])
    p.add_argument('--spines',type=int,nargs='+',default=[4])
    p.add_argument('--chunks',type=int,nargs='+',default=[16,32])
    p.add_argument('--mib',type=int,default=4)
    p.add_argument('--widths',type=int,nargs='+',default=[1,2,4,8,0])
    p.add_argument('--depth',type=int,nargs='+',default=[1,2])
    p.add_argument('--seeds',type=int,nargs='+',default=[7751])
    p.add_argument('--policies',nargs='+',default=['fixed','ecmp'],choices=['ecmp','count','fixed'])
    p.add_argument('--workers',type=int,default=2)
    a=p.parse_args()
    tasks=[(n,k,c,w or n,d,policy,seed) for n,k,c,w,d,policy,seed in product(
        a.hosts,a.spines,a.chunks,a.widths,a.depth,a.policies,a.seeds)]
    if len(tasks)!=len(set(tasks)):raise ValueError('duplicate task')
    def run(n,k,c,w,d,policy,seed):
        work=ROOT/'runs/fanout'/f'n{n}-k{k}-m{a.mib}-c{c}-w{w}-d{d}-{policy}-s{seed}'
        return trial(work,Fabric(n//8,8,k),a.mib*2**20,c,w,d,policy,seed)
    parallel(tasks,run,a.workers,ROOT/'results/diversity'/f'fanout_{a.tag}.csv')


if __name__=='__main__':main()
