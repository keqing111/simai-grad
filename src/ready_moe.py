"""Control-sufficient summaries for compute-constrained MoE dispatch and return."""
from __future__ import annotations
import argparse
from dataclasses import dataclass,replace
from functools import lru_cache
from itertools import product
import numpy as np

from .moe_next import WIDTH,Demand,assign,place,quotas,sample,signature,weights
from .moe_next_audit import check
from .moebudget import route
from .study import digest,parallel,rng
from .ready_moe_control import SEEDS,OUT,fabric,measure

CASES = ((128,'mixed'),(128,'transition'),(128,'uniform'),(128,'partial'),(128,'shift'),
         (256,'mixed'),(256,'transition'),(256,'uniform'))
BATCHES = [(n,c,s) for (n,c),s in product(CASES,SEEDS)]
INDEX = dict(cpu=7,always=16,full=16,thin=7,probe=9)


@dataclass(frozen=True)
class Summary:
    racks: np.ndarray
    columns: dict
    payload: int


def demand(n,case,seed):
    check((n,case,seed) in BATCHES,'unknown demand')
    before,now = weights(n,seed,'shift' if case=='transition' else case)
    if case=='transition':
        now = .75*before+.25*now
    history = sample(seed,65102,before,128).sum(axis=0)
    current = sample(seed,65103,now,64)
    return Demand(history,current,rng(seed,65104).permutation(n),64)


def columns(history,pairs,index):
    n = len(history)
    pair_ids = tuple(i for p in pairs for i in p)
    check(len(set(pair_ids))==len(pair_ids)==3*n//16 and index in (7,9,16),'invalid layout')
    if index==16:
        return tuple(range(n))
    if index==7:
        return pair_ids
    rest = sorted(set(range(n))-set(pair_ids),key=lambda i:(-history[i],i))
    return pair_ids+tuple(rest[:n//8])


def pack(d,pairs,index):
    """A row is the payload sent by one source. Only history chooses the columns."""
    chosen = columns(d.history,pairs,index)
    n = d.hosts
    check(d.current.min()>=0 and d.current.max()<=255,'8-bit overflow')
    result = d.current[:,chosen].astype('uint8')
    if index!=16:
        total = d.current.reshape(n,-1,8).sum(axis=2)
        check(total.max()<=65535,'rack counter overflow')
        result = np.concatenate([result,total.astype('<u2').view('uint8')],axis=1)
    check(result.shape==(n,n*index//16),'unexpected width')
    return result.tobytes()


def unpack(history,pairs,index,payload):
    n = len(history)
    chosen = columns(history,pairs,index)
    width = index*n//16
    check(len(payload)==n*width,'truncated payload')
    encoded = np.frombuffer(payload,'uint8').reshape(n,width)
    table = {i:encoded[:,j].astype(np.int64) for j,i in enumerate(chosen)}
    if index==16:
        rack = encoded.astype(np.int64).reshape(n,-1,8).sum(axis=2)
    else:
        rack = encoded[:,len(chosen):].copy().view('<u2').astype(np.int64)
    check((rack.sum(axis=1)==512).all(),'task conservation')
    return Summary(rack,table,width)


def allocate(info,pairs,balance):
    """Read only the received summary, never the hidden counts of other experts."""
    total = {j:int(col.sum()) for j,col in info.columns.items()}
    physical = dict(total)
    rack = info.racks.sum(axis=0)
    shares = {}
    for e,g in pairs:
        q = max(0,(total[e]-total[g])//2)
        shares[e] = q
        physical[e] -= q
        physical[g] += q
        rack[e//8] -= q
        rack[g//8] += q
    missing = np.full(len(rack),8)
    residual = rack.copy()
    for i,x in physical.items():
        missing[i//8] -= 1
        residual[i//8] -= x
    check((residual>=0).all() and not residual[missing==0].any(),'bad residual')
    cap = max(physical.values())
    for x,k in zip(residual,missing,strict=True):
        if k:
            cap = max(cap,int((x+k-1)//k))
    if balance:
        for e,g in sorted(pairs,key=lambda p:(-total[p[0]],p[0])):
            a,b = e//8,g//8
            old = shares[e]
            low,high = max(0,total[e]-cap),min(total[e],cap-total[g])
            check(low<=old<=high,'CPU allocation infeasible')
            q = int(min(high,max(low,old+(rack[a]-rack[b])//2)))
            shares[e] = q
            rack[a] -= q-old
            rack[b] += q-old
    return int(cap),shares


def remote(info,pairs,shares,sources):
    """Guest-local sources precede third-party and then home-local sources."""
    rack = info.racks.copy()
    for e,g in pairs:
        left = shares[e]
        for s in sorted(sources,key=lambda s:(s//8!=g//8,s//8==e//8)):
            if not left:
                break
            take = min(left,int(info.columns[e][s]))
            rack[s,e//8] -= take
            rack[s,g//8] += take
            left -= take
        check(left==0 and (rack>=0).all(),'infeasible transfer')
    rack[np.arange(len(rack)),np.arange(len(rack))//8] = 0
    return rack


def activate(cpu,other):
    return (100*int(other.sum(axis=0).max())<=98*int(cpu.sum(axis=0).max()) and
            100*int(other.sum())<=101*int(cpu.sum()))


def schedule(n,seed,x):
    matrix = [(int(s),int(8*r+s%8),int(x[s,r])*WIDTH) for s,r in zip(*np.nonzero(x))]
    rng(seed,65105).shuffle(matrix)
    back = [(v,u,b) for u,v,b in matrix]
    rng(seed,65308).shuffle(back)
    net = fabric(n)
    return [replace(f,job=0,step=i) for i,m in enumerate((matrix,back)) for f in route(m,net,{},'greedy')]


@lru_cache(maxsize=80)
def policies(n,case,seed):
    d = demand(n,case,seed)
    pairs = place(d.history,'hot',3*n//32)
    opts = {}
    seen = {}
    for method,index in INDEX.items():
        payload = pack(d,pairs,index)
        info = unpack(d.history,pairs,index,payload)
        bound,q = allocate(info,pairs,method!='cpu')
        x = remote(info,pairs,q,d.sources)
        if method=='cpu':
            cpu_q,cpu_x = q,x
        active = method=='always' or (method!='cpu' and activate(cpu_x,x))
        proposed = int(x.sum(axis=0).max())
        if not active:
            q,x = cpu_q,cpu_x
        # Audit via the complete matrix only AFTER the decision.
        work = assign(d,pairs,q)
        check_x = work.reshape(n,-1,8).sum(axis=2)
        check_x[np.arange(n),np.arange(n)//8] = 0
        check(np.array_equal(check_x,x),'compressed demand mismatch')
        peak = int(work.sum(axis=0).max())
        if method=='cpu':
            cap = peak
            check(q==quotas(d.current,pairs,'cpu'),'CPU disagreement')
        if method=='always':
            check(q==quotas(d.current,pairs,'net'),'full disagreement')
        check(peak<=cap and bound<=cap,'task limit')
        key = x.tobytes()
        canonical = seen.setdefault(key,method)
        meta = dict(n=n,case=case,seed=seed,method=method,reference=f'data-{n}-{case}-{seed}-{canonical}',
                    index=index,bytes_per_source=info.payload,active=int(active),witness=bound,peak=peak,
                    cpu_cap=cap,proposed=proposed,incoming=int(x.sum(axis=0).max()),
                    one_way_bytes=int(x.sum())*WIDTH,history_sha=signature(d.history),
                    logical_sha=signature(d.current),pair_sha=signature(pairs),control_sha=digest(payload.hex()),
                    quota_sha=signature(sorted(q.items())),work_sha=signature(work),send_sha=signature(x))
        opts[method] = (canonical,meta,x)
    return opts


def grid():
    return [(n,c,s,m) for n,c,s in BATCHES for m,(owner,_,_) in policies(n,c,s).items() if m==owner]


def trial(n,case,seed,method):
    owner,meta,x = policies(n,case,seed)[method]
    check(method==owner,'redundant action')
    return dict(n=n,case=case,seed=seed,owner=owner,**measure(meta['reference'],n,seed,schedule(n,seed,x)))


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--workers',type=int,default=4,choices=range(1,5))
    a = cli.parse_args()
    parallel(grid(),trial,a.workers,OUT/'runs.csv')
