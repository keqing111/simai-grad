"""Fresh SimAI trials for quota selection with identical resident replicas."""
from __future__ import annotations

import argparse
from functools import lru_cache
from itertools import product
import numpy as np
from .diagnostics import read
from .evaluate import check_run
from .lab import Fabric, ROOT, render
from .moebudget import route
from .moe_next import WIDTH, assign, demand, place, quotas, signature
from .study import digest, execute, parallel, rng, sha

OUT = ROOT/'followup/moe_fixed'
CACHE = ROOT/'runs/moe_fixed'
SEEDS = tuple(range(19301,19309))
CASES = ('mixed','uniform','partial','shift','volume')
POLICIES = ('hot-cpu','hot-net')
ITEMS = list(product(CASES,SEEDS,POLICIES))


def classify(cpu,net,homes,old_peak,new_peak):
    """All comparisons are integer. No FCT or next-batch information is consumed."""
    a,b = max(cpu),max(net)
    tied = {i for i,v in enumerate(cpu) if v==a}
    reasons = dict(pressure=int(100*len(cpu)*a>=115*sum(cpu)),
                   covered=int(tied<=homes),
                   relief=int(100*b<=98*a),
                   bytes_ok=int(100*sum(net)<=101*sum(cpu)),
                   tasks_ok=int(new_peak<=old_peak))
    return {**reasons,'chosen':'hot-net' if all(reasons.values()) else 'hot-cpu'}


@lru_cache(None)
def alternatives(case,seed):
    if case not in CASES or seed not in SEEDS:
        raise ValueError('unregistered demand')
    d = demand(case,seed)
    pairs = place(d.history,'hot',12)
    homes = {e//8 for e,_ in pairs}
    opts = {}
    incoming = {}
    for policy in POLICIES:
        q = quotas(d.current,pairs,policy.split('-')[1])
        assigned = assign(d,pairs,q)
        remote = assigned.reshape(128,16,8).sum(axis=2)
        remote[np.arange(128),np.arange(128)//8] = 0
        incoming[policy] = [int(x) for x in remote.sum(axis=0)]
        stats = dict(case=case,seed=seed,policy=policy,copies=len(pairs),moved=sum(q.values()),
                     peak_tasks=int(assigned.sum(axis=0).max()),peak_in=max(incoming[policy]),
                     ingress_us=max(incoming[policy])*WIDTH*8/400/1000,
                     pair_sha=signature(pairs),logical_sha=signature(d.current),
                     work_sha=signature(assigned),history_sha=signature(d.history))
        opts[policy] = (stats,remote)
    flags = classify(incoming['hot-cpu'],incoming['hot-net'],homes,
                     *(opts[p][0]['peak_tasks'] for p in POLICIES))
    return opts,flags


def plan(case,seed,policy):
    opts,flags = alternatives(case,seed)
    stats,remote = opts[policy]
    matrix = [(int(s),int(8*r+s%8),int(remote[s,r])*WIDTH) for s,r in zip(*np.nonzero(remote))]
    rng(seed,65105).shuffle(matrix)
    net = Fabric(16,8,4,edge=100,trunk=100)
    flows = route(matrix,net,{},'greedy')
    if matrix!=[(f.src,f.dst,f.size) for f in flows] or any(f.path not in range(4) for f in flows):
        raise ValueError('invalid network plan')
    return dict(**stats,**flags,input_sha=digest(render(net,flows))),net,flows


def trial(case,seed,policy):
    stats,net,flows = plan(case,seed,policy)
    w = CACHE/f'{case}-{seed}-{policy}'
    rec = execute(w,net,flows,'fixed',seed,audit=True,buffer_mib=128)
    audit = check_run(w,dict(policy='fixed',seed=seed,**rec),paths=True)
    rows = read(w)
    if rec['input_sha']!=stats['input_sha'] or audit['observed']!=len(flows):
        raise ValueError('incomplete trial')
    if 'Drop: queue:' in (w/'console.log').read_text():
        raise ValueError('queue drop')
    for f,r in zip(flows,rows,strict=True):
        if r['ready_ns'] or r['launch_ns'] or f.path!=r['observed'] or f.path!=r['path']:
            raise ValueError('launch or actual path mismatch')
    ns = [r['finish_ns'] for r in rows]
    order = sorted(ns)
    left = (len(ns)-1)*95//100
    return dict(**stats,bytes=rec['bytes'],qps=len(flows),pfc=rec['pfc_pause'],cct_us=rec['span_us'],
                p95_us=rec['p95_us'],observed=audit['observed'],fct_sha=sha(w/'fct.txt'),
                times_sha=signature(ns),binary=audit['executable'],lower_ns=order[left],
                upper_ns=order[left+1],last_ns=order[-1],last_id=ns.index(order[-1]),
                last_dst=flows[ns.index(order[-1])].dst,packets=sum(r['packets'] for r in rows))


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--workers',type=int,choices=(1,2,3),default=3)
    parallel(ITEMS,trial,cli.parse_args().workers,OUT/'runs.csv')
