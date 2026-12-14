"""Fixed-path admission under mixed fragmentation with an incumbent overlap cap."""
from __future__ import annotations

import argparse
from dataclasses import replace
from functools import lru_cache
from itertools import product

from .diagnostics import read
from .evaluate import check_run
from .lab import BIN, ROOT, Fabric
from .pilots import allreduce
from .placement_next_build import EXE
from .place import Batch, ROUNDS, assign, batch as old_batch, report, ring_edges
from .study import digest, execute, parallel, rng, sha

OUT = ROOT/"followup/placement"
RAW = ROOT/"runs/placement_next"
SEEDS = tuple(range(17301,17313))
METHODS = ("size_color","size_guard","binary_guard","fit_guard","loose","safe")
PROFILES = {
    "ordinary": (16,4,(1,2,3,4),100000),
    "scale":    (32,4,(1,2,3,4),100000),
    "easy":     (16,4,(1,1,2,2),100000),
    "dual":     (16,2,(1,1,2,2),100000),
    "dense":    (16,4,(3,3,4,4),100000),
    "late":     (16,4,(3,3,4,4),500000),
}
ITEMS = tuple(product(PROFILES, SEEDS, METHODS))
UNEVEN = {'slack':(3,3),'partial':(3,4),'packed':(4,4),
          'fast_slack':(3,3),'fast_packed':(4,4)}
EXTRA_SEEDS = tuple(range(17351,17363))
EXTRA = tuple(product(UNEVEN, EXTRA_SEEDS, METHODS))
REVISIT_SEEDS = tuple(range(8311,8327))
REVISIT = tuple(product(('revisit',), REVISIT_SEEDS, METHODS))
PARTS = {1:(4,),2:(2,2),3:(2,1,1),4:(1,1,1,1)}


def require(ok, why):
    if not ok:
        raise ValueError(why)


@lru_cache(None)
def batch(case,seed):
    if case=='revisit':
        return old_batch('holdout',seed)
    if case in UNEVEN:
        n,spines,types,gap = 16,4,(),100000
        widths = {3:(2,2,2),4:(2,2,1,1)}
        vectors = [(1,1),(1,1)]+[widths[d] for d in UNEVEN[case]]
    else:
        n,spines,types,gap = PROFILES[case]
        vectors = [PARTS[d] for d in types]
    layout = rng(seed,951)
    slots = [list(map(int, layout.permutation(8)+8*r)) for r in range(n)]
    order = list(map(int,layout.permutation(n)))
    old = [[] for _ in range(n//2)]
    w = n//4
    for index,counts in enumerate(vectors):
        ids = list(map(int,layout.permutation(w)+w*(index%2)))
        for i,a in enumerate(order[index*w:(index+1)*w]):
            for k,count in enumerate(counts):
                old[ids[(i+k)%w]].extend(slots[a].pop() for _ in range(count))
    layout.shuffle(old)
    jobs = n//2 + n*3//8
    sizes = tuple(int(x) for x in rng(seed,952).choice([2**18,2**19,2**20],size=jobs))
    starts = tuple(int(x) for x in rng(seed,953).integers(gap+1,size=jobs))
    return Batch(Fabric(leaves=n,per_leaf=8,spines=spines),
                 tuple(tuple(sorted(g,key=lambda h:h//8)) for g in old),
                 tuple(map(tuple,slots)), sizes, starts, ())


def ports(a,b,k):
    return ('u',a,k), ('d',b,k)


def ownership(spec, paths):
    old = set(ring_edges(spec.residents))
    owner = {p:j for (j,a,b),k in paths.items() if (j,a,b) in old for p in ports(a,b,k)}
    require(len(owner)==2*len(old),'old paths must start isolated')
    return owner


def exposure(spec, paths):
    owner = ownership(spec,paths)
    return {p:min(spec.sizes[j],spec.sizes[owner[p]])
            for (j,a,b),k in paths.items() if j>=len(spec.residents)
            for p in ports(a,b,k) if p in owner}


def repair(spec, protect):
    """One greedy sweep over disjoint rack pairs; at most one new ring per rack."""
    groups,base = assign(spec,"size_guard")
    start = len(spec.residents)
    old = ownership(spec,base)
    cap = exposure(spec,base)
    labels = {j:(g[0]//8,g[-1]//8) for j,g in enumerate(groups) if j>=start}
    idle = set(range(spec.fabric.leaves))-{r for pair in labels.values() for r in pair}

    @lru_cache(None)
    def direction(size,a,b):
        choices = []
        for k in range(spec.fabric.spines):
            values = []
            for port in ports(a,b,k):
                v = min(size,spec.sizes[old[port]]) if port in old else 0
                if protect and v>cap.get(port,0):
                    break
                values.append(v)
            else:
                choices.append((max(values),sum(values),k))
        return min(choices, default=None)

    @lru_cache(None)
    def evaluate(size,pair):
        a,b = pair
        x,y = direction(size,a,b),direction(size,b,a)
        if x is None or y is None:
            return None
        return x[1]+y[1],x[0]+y[0],x[2],y[2]

    for j in sorted(labels,key=lambda v:(-spec.sizes[v],v)):
        pair = labels[j]
        before = evaluate(spec.sizes[j],pair)
        best,best_move = (0,0),None
        for i,a in enumerate(pair):
            for other,occupied in [*labels.items(),(None,sorted(idle))]:
                if other==j:
                    continue
                for t,b in enumerate(occupied):
                    if len(spec.idle[a])!=len(spec.idle[b]):
                        continue
                    candidate = (b,pair[1]) if i==0 else (pair[0],b)
                    after = evaluate(spec.sizes[j],candidate)
                    if after is None:
                        continue
                    delta = (after[0]-before[0],after[1]-before[1])
                    swap = None
                    if other is not None:
                        swap = (a,occupied[1]) if t==0 else (occupied[0],a)
                        prior = evaluate(spec.sizes[other],occupied)
                        alt = evaluate(spec.sizes[other],swap)
                        if alt is None:
                            continue
                        delta = tuple(delta[u]+alt[u]-prior[u] for u in (0,1))
                    if delta<best:
                        best,best_move = delta,(candidate,other,swap,a,b)
        if best_move:
            labels[j],other,swap,a,b = best_move
            if other is None:
                idle.remove(b)
                idle.add(a)
            else:
                labels[other] = swap
    pins = {e:k for e,k in base.items() if e[0]<start}
    final = list(spec.residents)
    for j,(a,b) in labels.items():
        final.append(spec.idle[a]+spec.idle[b])
        _,_,pins[j,a,b],pins[j,b,a] = evaluate(spec.sizes[j],(a,b))
    return tuple(final),pins


def decision(spec,method):
    if method in ('loose','safe'):
        return repair(spec,method=='safe')
    return assign(spec,method)


def make(spec,method):
    groups,paths = decision(spec,method)
    flows = []
    for j,hosts in enumerate(groups):
        for flow in allreduce(hosts,spec.sizes[j],"ring",job=j,start=spec.starts[j]):
            flows.append(replace(flow,path=paths.get((j,flow.src//8,flow.dst//8),-1)))
    return groups,paths,flows


def work(case,seed,method):
    return RAW/f"{case}-{seed}-{method}"


def trial(case,seed,method):
    spec = batch(case,seed)
    _,paths,flows = make(spec,method)
    folder = work(case,seed,method)
    priority = case.startswith('fast_')
    m = execute(folder,spec.fabric,flows,'fixed',seed,audit=True,binary=EXE if priority else BIN)
    audit = check_run(folder,dict(m,policy="fixed",seed=seed),paths=True)
    rows = read(folder)
    verify_trace(spec,flows,rows)
    control = int((folder/'control_count.txt').read_text()) if priority else 0
    require(not priority or control>=audit['observed'],'missing ACKs')
    out = dict(case=case,seed=seed,method=method,**report(spec,rows),
                n=m["n"],bytes=m["bytes"],cross=audit["observed"],pfc=m['pfc_pause'],
                input_sha=m["input_sha"],qp_sha=sha(folder/"fct.txt"),
                binary=audit['executable'],topo_sha=digest(spec.fabric.topology()))
    if case in UNEVEN:
        out.update(control=control,port_sha=digest(' '.join(str(x['port']) for x in rows)))
    return out


def verify_trace(spec,flows,rows):
    last = {}
    for f,x in zip(flows,rows,strict=True):
        require((f.job,f.step,f.src,f.dst,f.size)==
                (x['job'],x['step'],x['src'],x['dst'],x['bytes']),'changed flow')
        require(f.path==x['path']==x['observed'],'wrong selected/actual spine')
        start = spec.starts[f.job] if f.step==0 else last[f.job,f.step-1]
        require(start==x['ready_ns'],'invalid start or barrier')
        key = f.job,f.step
        last[key] = max(last.get(key,0),x['finish_ns'])
    require(len(last)==len(spec.sizes)*ROUNDS,'incomplete collective')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=int,default=4,choices=range(1,5))
    run = parser.add_mutually_exclusive_group()
    run.add_argument('--extra',action='store_true')
    run.add_argument('--revisit',action='store_true')
    args = parser.parse_args()
    items,name = ((EXTRA,'extra') if args.extra else
                  (REVISIT,'revisit') if args.revisit else (ITEMS,'trials'))
    parallel(items,trial,args.workers,OUT/(name+'.csv'))
