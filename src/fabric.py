"""Input generation, paired trials and record-level checks for KV transfers."""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path
from dataclasses import dataclass,asdict,replace
from itertools import product
from functools import lru_cache
import numpy as np
from .lab import Flow, Offer, Fabric, ROOT, BIN
from .study import ark_traffic, execute, parallel, rng, sha

TRACE_REV='e6b51fa73d506b91af3c5ee1973975d238deb0b1'
TRACE_DIGEST={
    'conversation':'b8cbb061a85206d729d91cdc2981f43c9e0d99209dce588d3af5f7934408b9df',
    'toolagent':'48a2db1a13d3bc05e6330140c64f604ba366df20d3c9e128b5c35a01c1fa5f71',
    'synthetic':'bd070915a98fc0ed264d7cfef2ce746002eb3076a695ec31ba2674c0111ec131',
}
_ranks=np.arange(1,51430,dtype=float)
MEAN_BYTES=np.average(_ranks+999,weights=_ranks**(-.7))*131072


@lru_cache(None)
def trace_data(name):
    p=ROOT/'runs/traces'/f'{name}.jsonl'
    if not p.exists() or sha(p)!=TRACE_DIGEST[name]:
        raise ValueError(f'Run python3 -m tools.traces for {name}')
    with p.open() as f:
        return [(r['timestamp'],r['input_length']) for r in map(json.loads,f)]


@dataclass(frozen=True)
class Spec:
    hosts:int=64
    per_leaf:int=8
    spines:int=4
    load:float=.65
    qps:float=0
    n:int=512
    scale:int=256
    choices:int=2
    shape:str='uniform'
    burst:int=16
    offset:int=0
    jitter:bool=False
    cc:int=1
    edge:int=100
    trunk:int=100
    slow:bool=False
    control_ns:int=0
    lag_ns:int=0
    service_ns:int=0
    mtu:int=9000
    latency_ns:int=500

    def fabric(self):
        if (self.hosts%(2*self.per_leaf) or not 1<=self.choices<=self.hosts//2 or
            min(self.n,self.burst,self.scale)<1 or self.offset<0 or self.load<0 or self.qps<0):
            raise ValueError('bad study parameters')
        leaves=self.hosts//self.per_leaf
        slow=tuple((j,j%self.spines) for j in range(leaves)) if self.slow else ()
        return Fabric(leaves,self.per_leaf,self.spines,self.edge,self.trunk,
                      latency_ns=self.latency_ns,slow_links=slow)

    def capacity(self):
        return self.hosts//(2*self.per_leaf)*self.spines*self.trunk


def offered(spec,flows):
    span=flows[-1].start_ns-flows[0].start_ns
    return 8*sum(f.size for f in flows)/span/spec.capacity() if span else 0.


def trace_payload(spec,seed,trace):
    chunk=trace[spec.offset:spec.offset+spec.n]
    if len(chunk)!=spec.n: raise ValueError('trace overrun')
    stamps,lengths=np.asarray(chunk,dtype=np.int64).T
    sizes=np.maximum(1,np.rint(lengths*131072/spec.scale)).astype(np.int64)
    ns=(stamps-stamps[0])*1.e6
    if min(lengths)<1 or np.min(np.diff(ns),initial=0)<0:raise ValueError('bad trace')
    if spec.jitter:
        # Counterfactual: uniformly spread collapsed online timestamps over each bin.
        # Keep input order and individual transfer sizes fixed.
        clock=rng(seed,7)
        times,start,n=np.unique(ns,return_index=True,return_counts=True)
        for j,(lo,count) in enumerate(zip(start,n)):
            width=min(3.e9,times[j+1]-times[j]) if j+1<len(n) else 3.e9
            ns[lo:lo+count]+=np.sort(clock.random(count))*width
    if spec.load:
        if ns[-1]<=ns[0]:raise ValueError('zero window span')
        ns=ns*(8*float(sizes.sum())/(spec.capacity()*spec.load))/(ns[-1]-ns[0])
    return np.rint(ns).astype(np.int64),sizes


def demands(spec,seed,trace=None):
    spec.fabric()
    n,h=spec.n,spec.hosts//2
    if spec.shape in TRACE_DIGEST:
        times,sizes=trace_payload(spec,seed,trace_data(spec.shape) if trace is None else trace)
    elif spec.shape in ('uniform','hot','burst'):
        qps=spec.qps or (spec.load*spec.capacity()*1e9/8/MEAN_BYTES)
        raw=ark_traffic(seed,qps,n,spec.scale)
        times,sizes=[x.start_ns for x in raw],[x.size for x in raw]
        if spec.shape=='burst':
            times=np.repeat(np.asarray(times)[::spec.burst],spec.burst)[:n]
    else:
        raise ValueError('unknown workload')
    src=rng(seed,2).integers(0,h,n)
    def draw(g,n):
        x=g.integers(h,2*h,n)
        if spec.shape=='hot':
            x=np.where(g.random(n)<.5,g.integers(h,h+max(1,h//4),n),x)
        return x
    dst=[draw(rng(seed,3),n)]
    for i in range(1,spec.choices):
        g=rng(seed,40+i)
        x=draw(g,n)
        while True:
            dup=np.any(np.array(dst)==x,axis=0)
            if not np.any(dup):break
            x[dup]=draw(g,dup.sum())
        dst.append(x)
    flows=[]
    for t,s,choices,b in zip(times,src,zip(*dst),sizes):
        offers=tuple(Offer(int(d),int(b)) for d in choices)
        flows.append(Flow(int(t),int(s),offers[0].dst,int(b),offers=offers))
    return flows


def inspect(work,spec,flows):
    with (Path(work)/'flows.csv').open() as f:
        rows=sorted(({k:int(v) for k,v in r.items()} for r in csv.DictReader(f)),key=lambda r:r['id'])
    cpu=np.loadtxt(Path(work)/'schedule_ns.txt',ndmin=1)
    if len(cpu)!=len(rows) or len(rows)!=len(flows):
        raise ValueError('missing decisions')
    def values(k):return np.asarray([r[k] for r in rows])
    src,dst,b=values('src'),values('dst'),values('bytes')
    up,down=values('up_n'),values('down_n')
    delay=values('finish_ns')-values('ready_ns')
    total_time=(delay+values('penalty_ns'))/1000.
    h=spec.hosts//2
    dest_bytes=np.bincount(dst-h,weights=b,minlength=h)
    if any(r['src']!=f.src or Offer(r['dst'],r['bytes'],r['penalty_ns']) not in f.offers
           for r,f in zip(rows,flows)):
        raise ValueError('violated eligible set')
    # Queue occupancy here is the controller's observable active-flow count,
    # not switch-buffer depth. With delayed releases it includes stale entries.
    return dict(moved=sum(r['dst']!=f.dst for r,f in zip(rows,flows)),
                collision=float(np.mean((up+down)>0)),up_busy=float((up>0).mean()),
                down_busy=float((down>0).mean()),rx_busy=float((values('rx_n')>0).mean()),
                tx_busy=float((values('tx_n')>0).mean()),mean_trunk_n=float(np.maximum(up,down).mean()),
                mean_total_us=float(total_time.mean()),p95_total_us=float(np.quantile(total_time,.95)),
                link_load=offered(spec,flows),active_sources=len(np.unique(src)),
                active_decoders=len(np.unique(dst)),dst_cv=float(dest_bytes.std()/dest_bytes.mean()),
                max_dst_share=float(dest_bytes.max()/dest_bytes.sum()),
                schedule_p50_ns=float(np.median(cpu)),schedule_p95_ns=float(np.quantile(cpu,.95)),
                schedule_mean_ns=float(cpu.mean()),mean_control_ns=float((values('launch_ns')-values('ready_ns')).mean()))


def run_one(work,spec,seed,policy,binary=BIN,audit=True,flows=None):
    if flows is None: flows=demands(spec,seed)
    result=execute(work,spec.fabric(),flows,policy,seed,binary=binary,audit=audit,cc=spec.cc,
                   mtu=spec.mtu,extra=[spec.control_ns,spec.lag_ns,spec.service_ns],timeout=60000)
    info=inspect(work,spec,flows)
    return {**asdict(spec),'seed':seed,'policy':policy,**result,**info}


def run_suite(tag,specs,seeds,policies,workers,binary=BIN,audit=True):
    items=list(product(range(len(specs)),seeds,policies))
    if len(items)!=len(set(items)):raise ValueError('duplicate trial')
    def run(i,seed,policy):
        w=ROOT/'runs'/tag/f'v{i}-s{seed}-{policy}'
        return {'case':i,**run_one(w,specs[i],seed,policy,binary,audit)}
    parallel(items,run,workers,ROOT/'results'/f'{tag}.csv')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--tag',required=True)
    p.add_argument('--workers',type=int,default=3)
    p.add_argument('--binary',type=Path,default=BIN)
    p.add_argument('--seeds',type=int,nargs='+',default=[91,92])
    p.add_argument('--policies',nargs='+',default=['ecmp','ark','count','jsq+count','joint+count'])
    p.add_argument('--no-audit',action='store_true')
    p.add_argument('--configs',default='[{}]',help='JSON list of Spec keyword dictionaries')
    a=p.parse_args()
    run_suite(a.tag,[Spec(**kw) for kw in json.loads(a.configs)],a.seeds,a.policies,
              a.workers,a.binary.resolve(),not a.no_audit)
