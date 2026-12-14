"""Minimum peak remote ingress under disjoint expert replica pairs."""
from collections import deque
from itertools import product
import argparse
import numpy as np
from .moe_next import WIDTH, assign, demand, place, quotas, signature
from .moe_fixed import CASES, SEEDS
from .moebudget import route
from .diagnostics import read
from .evaluate import check_run
from .lab import Fabric, ROOT, render
from .moe_next_audit import check
from .study import digest, execute, parallel, rng, sha

OUT = ROOT/'evidence/ingress'
CACHE = ROOT/'runs/ingress'
ITEMS = list(product(CASES,SEEDS))


def incoming(d,pairs,q):
    a = assign(d,pairs,q)
    m = a.reshape(d.hosts,-1,8).sum(axis=2)
    m[np.arange(d.hosts),np.arange(d.hosts)//8] = 0
    return m,int(a.sum(axis=0).max())


def reduce_problem(d,pairs,limit):
    z = d.current.sum(axis=0)
    check(len(set(v for pair in pairs for v in pair))==2*len(pairs),'overlapping replicas')
    check(all(z[i]<=limit for i in set(range(d.hosts))-{e for e,g in pairs}),'uncovered peak')
    lo,arcs = {},[]
    for e,g in pairs:
        i,j = e//8,g//8
        u,v = max(0,int(z[e])-limit),min(int(z[e]),limit-int(z[g]))
        check(i!=j and 0<=u<=v,'infeasible peak')
        # Eliminate quotas that unnecessarily send guest-local or home-local work remotely.
        a = int(sum(d.current[8*j:8*j+8,e]))
        b = int(z[e]-sum(d.current[8*i:8*i+8,e]))
        lo[e] = min(v,max(u,a))
        top = min(v,max(u,b))
        arcs.append((i,j,top-lo[e]))
    base = incoming(d,pairs,lo)[0].sum(axis=0)
    return lo,arcs,list(map(int,base))


def send(base,arcs,bound):
    """Edmonds-Karp on a multigraph. Return a cut and a per-arc allocation."""
    n = len(base)
    source,sink = n,n+1
    graph = [[] for _ in range(n+2)]
    def edge(i,j,c):
        forward = [j,c,len(graph[j])]
        graph[i].append(forward)
        graph[j].append([i,0,len(graph[i])-1])
        return forward
    for i,b in enumerate(base):
        edge(source,i,b)
        edge(i,sink,bound)
    refs = [edge(*arc) for arc in arcs]
    total = 0
    while True:
        parent = {source:None}
        todo = deque([source])
        while todo and sink not in parent:
            i = todo.popleft()
            for item in graph[i]:
                j,c,_ = item
                if c and j not in parent:
                    parent[j] = i,item
                    todo.append(j)
        if sink not in parent:
            break
        path = []
        j = sink
        while j!=source:
            i,item = parent[j]
            path.append(item)
            j = i
        delta = min(x[1] for x in path)
        for item in path:
            item[1] -= delta
            graph[item[0]][item[2]][1] += delta
        total += delta
    cut = sum(1<<i for i in parent if i<n)
    return total,cut,[cap-r[1] for (_,_,cap),r in zip(arcs,refs,strict=True)]


def solve(d,pairs,limit):
    lo,arcs,base = reduce_problem(d,pairs,limit)
    low,high = 0,max(base)
    while low<high:
        mid = (low+high)//2
        if send(base,arcs,mid)[0]==sum(base):
            high = mid
        else:
            low = mid+1
    _,_,offset = send(base,arcs,high)
    q = {e:lo[e]+x for (e,_),x in zip(pairs,offset,strict=True)}
    cut = send(base,arcs,high-1)[1] if high else 0
    certify(d,pairs,limit,q,cut)
    return q,cut


def certify(d,pairs,limit,q,cut):
    """Independent witness on the original untrimmed quota intervals."""
    matrix,peak = incoming(d,pairs,q)
    check(peak<=limit,'violated task cap')
    inside = {r for r in range(d.hosts//8) if cut>>r&1}
    actual = int(max(matrix.sum(axis=0)))
    if not actual:
        return
    check(0<cut<(1<<(d.hosts//8)),'invalid cut mask')
    # Each pair minimizes traffic into the cut independently by preferring an outside end.
    z = list(map(int,d.current.sum(axis=0)))
    witness = {}
    for e,g in pairs:
        i,j = e//8,g//8
        u,v = max(0,z[e]-limit),min(z[e],limit-z[g])
        if j not in inside:
            witness[e] = v
        elif i not in inside:
            witness[e] = u
        else:
            witness[e] = min(v,max(u,int(d.current[8*j:8*j+8,e].sum())))
    best,cap = incoming(d,pairs,witness)
    lower = int(best[:,sorted(inside)].sum())
    check(cap<=limit and lower>len(inside)*(actual-1),'cut does not certify optimum')


def plan(case,seed):
    d = demand(case,seed)
    pairs = place(d.history,'hot',12)
    limit = incoming(d,pairs,quotas(d.current,pairs,'cpu'))[1]
    q,cut = solve(d,pairs,limit)
    remote,peak = incoming(d,pairs,q)
    active = [(int(s),int(8*r+s%8),int(remote[s,r])*WIDTH) for s,r in zip(*np.nonzero(remote))]
    rng(seed,65105).shuffle(active)
    net = Fabric(16,8,4,edge=100,trunk=100)
    flows = route(active,net,{},'greedy')
    check(active==[(f.src,f.dst,f.size) for f in flows],'flow mismatch')
    stats = dict(case=case,seed=seed,policy='minimum',cut=cut,quotas=' '.join(str(q[e]) for e,g in pairs),
                 copies=len(pairs),peak_tasks=peak,limit=limit,peak_in=int(max(remote.sum(axis=0))),
                 logical_sha=signature(d.current),pair_sha=signature(pairs),input_sha=digest(render(net,flows)))
    return stats,net,flows


def trial(case,seed):
    meta,net,flows = plan(case,seed)
    w = CACHE/f'{case}-{seed}'
    rec = execute(w,net,flows,'fixed',seed,audit=True,buffer_mib=128)
    audit = check_run(w,dict(rec,policy='fixed',seed=seed),paths=True)
    check(audit['observed']==len(flows) and meta['input_sha']==rec['input_sha'],'input mismatch')
    check('Drop: queue:' not in (w/'console.log').read_text(),'queue drop')
    rows = read(w)
    for f,r in zip(flows,rows,strict=True):
        check(f.path==r['observed']==r['path'] and not (r['launch_ns'] or r['ready_ns']),'bad path or time')
    ends = [x['finish_ns'] for x in rows]
    return dict(**meta,qps=len(rows),bytes=rec['bytes'],cct_us=rec['span_us'],p95_us=rec['p95_us'],
                fct_sha=sha(w/'fct.txt'),binary=audit['executable'],pfc=rec['pfc_pause'],
                times_sha=signature(ends),ends_ns=' '.join(map(str,ends)))


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--workers',type=int,default=3)
    parallel(ITEMS,trial,cli.parse_args().workers,OUT/'runs.csv')
