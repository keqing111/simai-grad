"""Independent SimAI trials for budgeted MoE home and replica assignment."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from functools import lru_cache
from itertools import product
import numpy as np

from .diagnostics import read
from .evaluate import check_run
from .lab import Fabric, ROOT, render
from .moebudget import route
from .study import digest, execute, parallel, rng, sha

OUT = ROOT/'followup/moe'
CACHE = ROOT/'runs/moe_next'
SEEDS = tuple(range(19101,19109))
CASES = ('mixed','partial','shift','spread','uniform','volume','scale')
POLICIES = ('none', 'hot-even', 'hot-cpu', 'hot-net', 'leaf-even', 'leaf-cpu', 'leaf-net')
ITEMS = list(product(CASES, SEEDS, POLICIES))
EXTRA_POLICIES = ('base-cpu','hot-even','hot-cpu','hot-net','guard-cpu','guard-net')
EXTRA = list(product(('budget',),range(19201,19209),EXTRA_POLICIES))
WIDTH = 8192


@dataclass(frozen=True)
class Demand:
    history: np.ndarray
    current: np.ndarray
    sources: np.ndarray
    tokens: int

    @property
    def hosts(self):
        return len(self.history)


def weights(n, seed, case):
    if n % 64 or case not in CASES:
        raise ValueError('bad load shape')
    generator = rng(seed,65101)
    leaves = generator.permutation(n//8)
    hot = leaves[:n//64]
    other = np.flatnonzero(~np.isin(np.arange(n)//8,hot))
    scattered = generator.choice(other,size=n//16,replace=False)
    before = np.ones(n)
    before[np.isin(np.arange(n)//8,hot)] = 1.8
    before[scattered] = 2.4
    if case == 'uniform':
        return np.ones(n),np.ones(n)
    if case == 'spread':
        before = generator.permutation(before)
    now = before.copy()
    if case in ('partial','shift'):
        now.fill(1.)
        keep = 1 if case=='partial' else 0
        spare = [i for i in leaves[n//64:] if i not in scattered//8]
        if len(spare)<len(hot)-keep:
            raise ValueError('insufficient cold leaves')
        moved = [*hot[:keep],*spare[:len(hot)-keep]]
        now[np.isin(np.arange(n)//8,moved)] = 1.8
        candidates = np.flatnonzero((before==1.) & (now==1.))
        now[generator.choice(candidates,size=n//16,replace=False)] = 2.4
    return before,now


def sample(seed,stream,weights,tokens):
    """Return integer top-8 assignment counts indexed by source and logical expert."""
    n = len(weights)
    generator = rng(seed,stream)
    out = np.empty((n,n),dtype=np.int64)
    for src in range(n):
        race = generator.exponential(size=(tokens,n))/weights
        ids = np.argpartition(race,7,axis=1)[:,:8]
        out[src] = np.bincount(ids.ravel(),minlength=n)
    if not (out.sum(axis=1)==tokens*8).all() or out.max()>tokens:
        raise ValueError('top-8 multiplicity')
    return out


@lru_cache(maxsize=64)
def demand(case,seed):
    n = 256 if case=='scale' else 128
    tokens = 128 if case=='volume' else 64
    old,now = weights(n,seed,'mixed' if case=='budget' else case)
    history = sample(seed,65102,old,128).sum(axis=0)
    current = sample(seed,65103,now,tokens)
    return Demand(history,current,rng(seed,65104).permutation(n),tokens)


def eplb(history,budget):
    """Replica IDs matching EPLB replicate_experts, before the one-spare restriction."""
    copies = np.ones(len(history),dtype=np.int64)
    sequence = []
    for _ in range(budget):
        chosen = int(np.argmax(history/copies))
        sequence.append(chosen)
        copies[chosen] += 1
    return sequence


def place(history,rule,limit=None):
    if rule=='none':
        return ()
    if rule not in ('hot','leaf','guard'):
        raise ValueError('bad placement')
    limit = len(history)//16 if limit is None else limit
    original = history.reshape(-1,8).sum(axis=1)
    forecast = original*2
    selected = set()
    if rule=='guard':
        # Estimate the reference peak only from historic expert totals.
        pred = history.copy()
        for e,g in place(history,'hot',limit):
            q = max(0,(history[e]-history[g])//2)
            pred[e] -= q
            pred[g] += q
        selected = {int(i) for i in np.flatnonzero(history>pred.max())}
        if len(selected)>limit:
            raise ValueError('infeasible mandatory set')
        for e in selected:
            forecast[e//8] -= history[e]
    for _ in range(limit-len(selected)):
        choices = (i for i in range(len(history)) if i not in selected)
        chosen = min(choices,key=lambda i:(-forecast[i//8] if rule in ('leaf','guard') else 0,-history[i],i))
        selected.add(chosen)
        forecast[chosen//8] -= history[chosen]
    used = set(selected)
    load = original*2
    out = []
    for e in sorted(selected,key=lambda j:(-history[j],j)):
        guest = min((k for k in range(len(history)) if k not in used and k//8!=e//8),
                    key=lambda k:(load[k//8],history[k],k))
        load[e//8] -= history[e]
        load[guest//8] += history[e]
        out.append((e,guest))
        used.add(guest)
    if len(used)!=2*limit:
        raise ValueError('duplicate, overlapping or missing replica')
    return tuple(out)


def quotas(current,pairs,rule):
    original = current.sum(axis=0)
    if rule=='none':
        if pairs:
            raise ValueError('unexpected replica')
        return {}
    if rule not in ('even','cpu','net'):
        raise ValueError('bad assignment')
    shares = {}
    physical = original.copy()
    for e,g in pairs:
        x = original[e]//2 if rule=='even' else max(0,(original[e]-original[g])//2)
        shares[e] = int(x)
        physical[e] -= x
        physical[g] += x
    if rule=='net':
        cap = int(physical.max())
        rack = physical.reshape(-1,8).sum(axis=1)
        for e,g in sorted(pairs,key=lambda pair:(-original[pair[0]],pair[0])):
            a,b = e//8,g//8
            q = shares[e]+int(rack[a]-rack[b])//2
            x = min(original[e],cap-original[g],max(0,original[e]-cap,q))
            diff = x-shares[e]
            rack[a] -= diff
            rack[b] += diff
            physical[e] -= diff
            physical[g] += diff
            shares[e] = int(x)
        if physical.max()>cap:
            raise ValueError('exceeded the cpu baseline peak')
    return shares


def assign(d,pairs,shares):
    """Route every logical activation once, using its own resident or guest."""
    matrix = d.current.copy()
    moved = np.zeros_like(matrix)
    for e,g in pairs:
        if e//8==g//8 or shares[e]<0 or shares[e]>d.current[:,e].sum():
            raise ValueError('impossible quota')
        remaining = shares[e]
        # Guest-local first, then external, finally home-local.
        for s in sorted(d.sources,key=lambda s:(s//8!=g//8,s//8==e//8)):
            if remaining==0:
                break
            count = min(remaining,d.current[s,e])
            matrix[s,e] -= count
            matrix[s,g] += count
            moved[s,e] = count
            remaining -= count
        if remaining:
            raise ValueError('unfilled quota')
    if (matrix<0).any() or not np.array_equal(matrix.sum(axis=1),d.current.sum(axis=1)):
        raise ValueError('bad physical assignments')
    rebuilt = matrix.copy()
    for e,g in pairs:
        rebuilt[:,e] += moved[:,e]
        rebuilt[:,g] -= moved[:,e]
    if not np.array_equal(rebuilt,d.current):
        raise ValueError('logical activation changed')
    return matrix


def signature(x):
    return digest(np.asarray(x,dtype='<i8').tobytes().hex())


def plan(case,seed,policy):
    if policy not in (EXTRA_POLICIES if case=='budget' else POLICIES):
        raise ValueError('unknown policy')
    d = demand(case,seed)
    n = d.hosts
    rule,_,selection = policy.partition('-')
    cap = 12 if case=='budget' and rule!='base' else n//16
    pairs = place(d.history,'hot' if rule=='base' else rule,cap)
    shares = quotas(d.current,pairs,selection or 'none')
    dispatched = assign(d,pairs,shares)
    local = dispatched.reshape(n,n//8,8).sum(axis=2)
    local[np.arange(n),np.arange(n)//8] = 0
    totals = local.sum(axis=0)
    matrix = [(int(s),int(r*8+s%8),int(local[s,r])*WIDTH) for s,r in zip(*np.nonzero(local))]
    rng(seed,65105).shuffle(matrix)
    net = Fabric(n//8,8,4,edge=100,trunk=100)
    flows = route(matrix,net,{},'greedy')
    if [(f.src,f.dst,f.size) for f in flows]!=matrix or any(f.path not in range(4) for f in flows):
        raise ValueError('path plan changed logical demand')
    stats = dict(case=case,seed=seed,policy=policy,hosts=n,tokens=d.tokens,
                 copies=len(pairs),moves=sum(shares.values()),peak_tasks=int(dispatched.sum(axis=0).max()),
                 total_tasks=int(d.current.sum()),peak_in=int(totals.max()),
                 ingress_us=int(totals.max())*WIDTH*8/400/1000,
                 num_reused=cap-len(set(eplb(d.history,cap))),
                 hist_sha=signature(d.history),logical_sha=signature(d.current),pair_sha=signature(pairs),
                 work_sha=signature(dispatched),input_sha=digest(render(net,flows)))
    return stats,net,flows


def trial(case,seed,policy):
    stats,net,flows = plan(case,seed,policy)
    w = CACHE/f'{case}-{seed}-{policy}'
    rec = execute(w,net,flows,'fixed',seed,audit=True,buffer_mib=128)
    audit = check_run(w,dict(policy='fixed',seed=seed,**rec),paths=True)
    rows = read(w)
    if rec['input_sha']!=stats['input_sha'] or audit['observed']!=len(flows):
        raise ValueError('wrong trial')
    if 'Drop: queue:' in (w/'console.log').read_text():
        raise ValueError('dropped packet')
    finish = []
    for f,r in zip(flows,rows,strict=True):
        if r['ready_ns']!=0 or r['launch_ns']!=0 or f.path!=r['observed'] or f.path!=r['path']:
            raise ValueError('launch or packet not on plan')
        finish.append(r['finish_ns'])
    obs = np.array(finish,dtype='<u4').tobytes()
    (w/'durations.bin').write_bytes(obs)
    return dict(**stats,bytes=rec['bytes'],qps=len(flows),pfc=rec['pfc_pause'],cct_us=rec['span_us'],
                p95_us=rec['p95_us'],observed=audit['observed'],fct_sha=sha(w/'fct.txt'),
                times_sha=sha(w/'durations.bin'),binary=audit['executable'])


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--workers',type=int,choices=range(1,5),default=3)
    cli.add_argument('--budget',action='store_true')
    a = cli.parse_args()
    parallel(EXTRA if a.budget else ITEMS,trial,a.workers,OUT/('budget.csv' if a.budget else 'runs.csv'))
