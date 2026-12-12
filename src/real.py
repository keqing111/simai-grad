"""Trace-informed tests. Traces provide input lengths, timestamps and block IDs only."""
from __future__ import annotations
from dataclasses import dataclass,replace
from functools import lru_cache
from itertools import product
from pathlib import Path
import argparse,csv,json,subprocess
from .design import group,series,compact,check_limits
from .fabric import ROOT,BIN,Spec,Flow,Offer,demands,run_one,trace_data,rng
from .study import parallel
from .netkv import Decoder,DecodeModel,Tier,offers,transfer_ns

CACHE_BINARY=ROOT/'bin/SimAINetkv'


@dataclass(frozen=True)
class CacheSpec(Spec):
    shape:str='toolagent'
    cache_blocks:int=32
    penalty:bool=False


@lru_cache(None)
def records(name):
    trace_data(name)  # Also verifies pinned SHA-256.
    with open(ROOT/'runs/traces'/f'{name}.jsonl') as raw:
        return [(r['timestamp'],r['input_length'],r['hash_ids']) for r in map(json.loads,raw)]


def warm_cache(rows,offset,h,limit,seed):
    if not 0<=offset<=len(rows) or h<1 or limit<1:raise ValueError('warm-up configuration')
    cache=[dict() for _ in range(h)]
    g=rng(seed,101)
    for _,length,hashes in rows[:offset]:
        lru=cache[int(g.integers(h))]
        for key in hashes[:length//512]:
            lru.pop(key,None)
            lru[key]=1
            if len(lru)>limit:lru.pop(next(iter(lru)))
    return [set(d) for d in cache]


def replay(spec,seed,rows):
    # Prefix reuse is frozen before the observation window. No treatment
    # can affect the advertised cache of the next request. The last block
    # is always transferred, even for a block-aligned prompt.
    if spec.scale>131072 or 131072%spec.scale:raise ValueError('exact bytes/token required')
    base=demands(spec,seed,trace=[(t,n) for t,n,_ in rows])
    h=spec.hosts//2
    cache=warm_cache(rows,spec.offset,h,spec.cache_blocks,seed)
    # Synthetic independent snapshots of exogenous background compute demand.
    # The units are simulation nanoseconds, not a GPU calibration.
    g=rng(seed,103)
    model=DecodeModel(16,65000,10000) if spec.penalty else DecodeModel(16,0,0)
    tier=Tier(spec.edge)
    flows=[]
    total=low=variable=0
    for f,(_,length,hashes) in zip(base,rows[spec.offset:]):
        candidates=[Decoder(a.dst,tier,2**60,cache[a.dst-h],
                    int(g.integers(1,17)) if spec.penalty else 0,
                    int(g.poisson(4)) if spec.penalty else 0) for a in f.offers]
        opts=tuple(offers(candidates,length,131072//spec.scale,
                          hashes[:(length-1)//512],model,block=512))
        total+=f.size
        low+=min(a.size for a in opts)
        variable+=int(len({a.size for a in opts})>1)
        flows.append(replace(f,size=opts[0].size,offers=opts))
    return flows,dict(uncached_bytes=total,min_bytes=low,differing=variable)


def counter_effect(options,active,chosen,gbps):
    """Two local decisions on the same observed state. No counterfactual timing claim."""
    def preferred(limit):
        return min(options,key=lambda x:
             transfer_ns(x.size,Tier(gbps),active,cap=limit)+x.penalty_ns).dst
    if chosen!=preferred(16):raise ValueError('NetKV capped choice mismatch')
    return int(active>16),int(active>16 and preferred(None)!=chosen)


def task(work,spec,seed,policy,rows=None,binary=CACHE_BINARY,audit=True):
    flows,meta=replay(spec,seed,records(spec.shape) if rows is None else rows)
    run=run_one(work,spec,seed,policy,binary,audit,flows)
    peaks=hits=changes=0
    if policy.startswith('netkv+'):
        # CPU reference formula checks every simulator-side NetKV choice.
        with open(Path(work)/'flows.csv') as inp:
            for r in csv.DictReader(inp):
                options=flows[int(r['id'])].offers
                active=int(r['tx_n'])
                peak,changed=counter_effect(options,active,int(r['dst']),spec.edge)
                peaks=max(peaks,active)
                hits+=peak
                changes+=changed
    return {**run,**meta,'netkv_active_max':peaks,'cap_hits':hits,'cap_changes':changes}


# Natural timing and full payload in five disjoint, spread-out windows.
# Each window is paired with one endpoint randomization. A partial final
# time bin may remain because window sizes are specified in requests.
online=('conversation','toolagent')
lengths=dict(conversation=12031,toolagent=23608,synthetic=3993)
natural_seeds=series(4101,5)
natural=[Spec(hosts=64,shape=k,n=384,scale=1,load=0,choices=4,jitter=j)
         for k,j in product(online,[False,True])]
stamp=[Spec(hosts=64,shape=k,n=lengths[k],scale=128,load=.65,choices=4,jitter=j)
       for k,j in [*product(online,[False,True]),('synthetic',False)]]
mixed=[CacheSpec(n=2048,scale=128,load=.65,choices=4,shape=k,offset=1500,cache_blocks=c,penalty=p)
       for k,(c,p) in product(online,[(32,False),(128,False),(32,True)])]
traces={'natural':group(natural,natural_seeds,compact,False),
        'timestamp':group(stamp,series(4201,4),compact,True),
        'mixedcache':group(mixed,series(4301,6),
                 'ecmp netkv+ecmp netkv+ark netkv+rescap netkv+social rack+social joint+rescap joint+social')}


def window(spec,seed):
    rows=trace_data(spec.shape)
    i=natural_seeds.index(seed)
    start=int((i+.5)*len(rows)/len(natural_seeds)-spec.n/2)
    while start>0 and rows[start-1][0]==rows[start][0]:start-=1
    return start


def run(tag,workers,binary):
    g=traces[tag]
    used=int(subprocess.check_output(['du','-s','-B1',str(ROOT.parent)]).split()[0])
    check_limits(g,workers,used)
    items=list(product(range(len(g.specs)),g.seeds,g.policies))
    def cell(i,seed,policy):
        s=g.specs[i]
        w=ROOT/'runs'/tag/f'v{i}-s{seed}-{policy}'
        if isinstance(s,CacheSpec):
            a=task(w,s,seed,policy,binary=binary,audit=g.audit)
        elif tag=='natural':
            start=window(s,seed)
            flows=demands(replace(s,offset=start),seed)
            a=run_one(w,s,seed,policy,binary,g.audit,flows)
            a['window_start']=start
        else:
            a=run_one(w,s,seed,policy,binary,g.audit)
        return dict(case=i,**a)
    parallel(items,cell,workers,ROOT/'results'/f'{tag}.csv')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('tags',nargs='+',choices=sorted(traces))
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--binary',type=Path,default=BIN,help='Simulator for natural and timestamp.')
    p.add_argument('--cache-binary',type=Path,default=CACHE_BINARY,help='Simulator with capped NetKV counter.')
    args=p.parse_args()
    for name in args.tags:
        binary=args.cache_binary if name=='mixedcache' else args.binary
        if not binary.is_file() and name=='mixedcache':
            raise FileNotFoundError('Run python3 tools/build_probe.py --netkv')
        run(name,args.workers,binary.resolve())
