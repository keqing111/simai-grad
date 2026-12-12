"""KV transfers sharing two-stage Clos links with uncontrollable AllReduce jobs."""
from __future__ import annotations
from dataclasses import dataclass,asdict,replace
from itertools import product
import argparse,csv,json
import numpy as np
from .lab import Fabric,Offer,render,ROOT
from .fabric import Spec,demands
from .pilots import allreduce
from .study import execute,parallel,metrics,digest,sha
from .design import series

BINARY=ROOT/'bin/SimAIMixed'


@dataclass(frozen=True)
class Mix:
    jobs:int=2
    n:int=768
    scale:int=128
    choices:int=4
    load:float=.55
    train_bytes:int=4194304
    iters:int=96
    compute_ns:int=150000
    shift_ns:int=0


def shared_inputs(m,seed):
    if m.jobs not in (0,1,2):raise ValueError('reserve two training hosts per leaf')
    # 6 out of 8 endpoints in every rack handle KV traffic. 2 are reserved
    # for training, also in control groups with zero or one background job.
    def node(h):return h//6*8+h%6
    s=Spec(hosts=48,per_leaf=6,spines=4,n=m.n,scale=m.scale,choices=m.choices,load=m.load)
    flows=[]
    for x in demands(s,seed):
        offers=tuple(Offer(node(d.dst),d.size) for d in x.offers)
        flows.append(replace(x,src=node(x.src),dst=node(x.dst),offers=offers,start_ns=x.start_ns+m.shift_ns))
    for j in range(m.jobs):
        placement=[h*8+6+j for h in range(8)]
        flows+=allreduce(placement,m.train_bytes,'rab',job=j,iters=m.iters,compute=m.compute_ns)
    return flows


def run_cell(work,m,seed,visibility,policy):
    f=shared_inputs(m,seed)
    fab=Fabric(8,8,4)
    mode=visibility+'-'+policy
    agg=execute(work,fab,f,mode,seed,binary=BINARY,audit=True,timeout=8000)
    with open(work/'flows.csv') as result:
        all_rows=sorted(({k:int(v) for k,v in r.items()} for r in csv.DictReader(result)),
                        key=lambda r:r['id'])
    kv,bg=all_rows[:m.n],all_rows[m.n:]
    if any(r['job']>=0 for r in kv) or any(r['job']<0 for r in bg):raise ValueError('bad job id')
    if any(r['ready_ns']!=0 for r in bg if r['step']==0): raise ValueError('late initial training')
    if len(bg)!=m.jobs*48*m.iters:raise ValueError('wrong number of QPs')
    ck=metrics(kv)
    jct=[max(r['finish_ns'] for r in bg if r['job']==j)/1000 for j in range(m.jobs)]
    if m.shift_ns and max(jct)*1000>kv[0]['ready_ns']:raise ValueError('control includes overlap')
    port_hash=digest(json.dumps([(r['src'],r['dst'],r['port'],r['path']) for r in bg]))
    train_bytes=sum(r['bytes'] for r in bg)
    if train_bytes!=m.train_bytes*m.iters*m.jobs*14:raise ValueError('not a complete AllReduce')
    kv_hash=digest(render(fab,f[:m.n]))
    return {**asdict(m),'seed':seed,'policy':policy,'visibility':visibility,**ck,
            'train_jct_us':float(np.mean(jct)) if jct else 0.,'train_max_us':max(jct,default=0.),
            'training_flows':len(bg),'training_bytes':train_bytes,'training_ports':port_hash,
            'kv_sha':kv_hash,'input_sha':agg['input_sha'],'elapsed_s':agg['elapsed_s'],
            'pfc_pause':agg['pfc_pause'],'qp_sha':sha(work/'fct.txt')}


methods=('ecmp','ark_rand','count','rescap','rack+social','joint+social')
seeds=series(5201,6)
scenarios=[(Mix(jobs=0),'blind')]+[(Mix(jobs=j),v) for j,v in product((1,2),('blind','known'))]
scenarios.extend([(Mix(jobs=j,shift_ns=2000000000),'blind') for j in (1,2)])


def items():
    return [(i,s,k) for i,(m,v) in enumerate(scenarios) for s in seeds
            for k in (['ecmp'] if m.shift_ns else methods)]


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--workers',type=int,default=3)
    args=p.parse_args()
    def trial(i,seed,k):
        m,v=scenarios[i]
        work=ROOT/'runs/mixed'/f'v{i}-s{seed}-{k}'
        return dict(case=i,**run_cell(work,m,seed,v,k))
    parallel(items(),trial,args.workers,ROOT/'results/mixed.csv')
