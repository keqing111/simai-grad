"""Alternative directions on the same SimAI RDMA fabric. No compute simulator."""
from __future__ import annotations
from itertools import product
import argparse
import csv
import numpy as np
from .lab import ROOT, Fabric, Flow
from .study import execute, parallel, write_csv


def allreduce(placement, size, alg, job=0, iters=1, start=0, compute=0, paths=0):
    """Round-level communication DAG. A barrier per round, not a NCCL kernel model."""
    n=len(placement)
    if n<2 or len(set(placement))!=n or size<=0 or size%n or (alg!='ring' and n&(n-1)):
        raise ValueError('bad rank or payload count')
    p=n.bit_length()-1
    if alg=='ring':
        rounds=[(0,size//n)]*(2*n-2)
    elif alg=='rab':
        half=[(1<<(p-1-i), size>>(1+i)) for i in range(p)]
        rounds=half+half[::-1]
    elif alg=='rd':
        rounds=[(1<<i,size) for i in range(p)]
    else:
        raise ValueError(alg)
    result=[]
    for it in range(iters):
        for r,(xor,amount) in enumerate(rounds):
            step=it*len(rounds)+r
            for i,src in enumerate(placement):
                dst=placement[(i+1)%n if not xor else i^xor]
                result.append(Flow(start if step==0 else 0,src,dst,amount,i%paths if paths else -1,
                                   job,step,compute if it and r==0 else 0))
    return result


def shift(profile):
    """CASSINI Table 1, equations 1-2, two identical jobs and one bottleneck."""
    a=np.asarray(profile,dtype=float)
    scores=[1-float(np.maximum(0,a+np.roll(a,i)-1).mean()) for i in range(len(a))]
    best=int(np.argmax(scores))
    return best, scores[best]


def stage_times(work):
    by_step={}
    with (work/'flows.csv').open() as inp:
        for f in csv.DictReader(inp):
            k=int(f['job']),int(f['step'])
            lo,hi=by_step.get(k,(10**30,-1))
            by_step[k]=min(lo,int(f['ready_ns'])),max(hi,int(f['finish_ns']))
    return by_step


def profile():
    fab=Fabric()
    ranks=[0,1,2,3,8,9,10,11]
    flows=allreduce(ranks,2**20,'rab',paths=4)
    work=ROOT/'runs/pilots/solo'
    execute(work,fab,flows,'fixed',55,audit=True)
    times=stage_times(work)
    comp=150000
    period=times[(0,5)][1]+comp
    points=np.arange(200)*period/200
    # Only the two cross-leaf steps use a trunk in this placement.
    demand=[float(any(times[0,i][0]<=t<times[0,i][1] for i in [0,5])) for t in points]
    i,score=shift(demand)
    delay=round(i*period/200)
    write_csv(ROOT/'results/shift.csv',[dict(period_ns=period,delay_ns=delay,score=score,
                    aligned=1-sum(demand)/len(demand),compute_ns=comp)])
    return delay,comp


def run(workers=3):
    root=ROOT/'runs/pilots'
    seeds=[71,72,73]
    # 1. Same byte count, compare ring, recursive doubling and Rabenseifner.
    def collective(n,alg,payload,slow):
        fab=Fabric(leaves=n//4,per_leaf=4,spines=4,slow_hosts=(0,) if slow else ())
        work=root/f'ar-{n}-{alg}-{payload}-{slow}'
        flows=allreduce(list(range(n)),payload,alg,paths=4)
        result=execute(work,fab,flows,'fixed',73,audit=True)
        return dict(ranks=n,algorithm=alg,payload=payload,reduced=slow,**result)
    items=list(product([8,32],['ring','rd','rab'],[2**14,2**20],[0,1]))
    parallel(items,collective,workers,ROOT/'results/pilot_collectives.csv')
    # 2. Repeated transfers of two groups with disjoint endpoints; include
    # startup offset in the final job completion time.
    delay,comp=profile()
    def temporal(seed,policy,offset):
        flows=[]
        for j in range(2):
            placement=[j*4+i for i in (0,1,2,3,8,9,10,11)]
            flows+=allreduce(placement,2**20,'rab',job=j,iters=8,start=j*offset,compute=comp,
                             paths=4 if policy=='fixed' else 0)
        work=root/f'shift-{seed}-{policy}-{offset}'
        result=execute(work,Fabric(),flows,policy,seed,audit=True)
        times=stage_times(work)
        itimes=[times[j,s+5][1]-times[j,s][0] for j in range(2) for s in range(0,48,6)]
        jct=[times[j,47][1] for j in range(2)]
        return dict(seed=seed,policy=policy,delay_ns=offset,jct_us=np.mean(jct)/1e3,
                    max_jct_us=max(jct)/1e3,comm_us=np.mean(itimes)/1e3,
                    tail_comm_us=np.quantile(itimes,.95)/1e3,**result)
    # fixed uses no randomized routing. Repeating it checks reproducibility.
    parallel(list(product(seeds,['ecmp','ark','fixed'],[0,delay])),temporal,workers,
             ROOT/'results/pilot_stagger.csv')
    # 3. Incast, alternate destinations, and congestion control sensitivity.
    def incast(fan,cc,spray):
        fab=Fabric(leaves=2,per_leaf=16,spines=8)
        flows=[Flow(0,i,16+(i if spray else 0),2**20) for i in range(fan)]
        work=root/f'incast-{fan}-{cc}-{spray}'
        result=execute(work,fab,flows,'ark',74,audit=True,cc=cc)
        return dict(fan=fan,cc=cc,distinct=spray,**result)
    parallel(list(product([2,8,16],[1,3,7,8],[0,1])),incast,workers,ROOT/'results/pilot_incast.csv')
    # 4. Placement and oversubscription for an AllReduce with a fixed rank DAG.
    def topology(spines,order,policy,seed):
        fab=Fabric(leaves=4,per_leaf=8,spines=spines)
        placement=list(range(32)) if order=='packed' else [i//4+8*(i%4) for i in range(32)]
        flows=allreduce(placement,2**20,'ring',paths=spines if policy=='fixed' else 0)
        work=root/f'topo-{spines}-{order}-{policy}-{seed}'
        cross=sum(f.size for f in flows if f.src//8!=f.dst//8)
        result=execute(work,fab,flows,policy,seed,audit=True)
        return dict(spines=spines,placement=order,policy=policy,seed=seed,cross_bytes=cross,**result)
    parallel(list(product([2,4,8],['packed','spread'],['ecmp','ark'],seeds)),topology,
             workers,ROOT/'results/pilot_topology.csv')


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--workers',type=int,default=3)
    run(ap.parse_args().workers)
